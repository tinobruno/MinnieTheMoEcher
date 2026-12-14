#include "agentic.hpp"
#include "agent_platform.hpp"
#include "agent_browser_memory.hpp"
#include "audit_v2.hpp"
#include "logging.hpp"
#include "tool_exec.hpp"
#include "mcp_client.hpp"

#include <httplib.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include <chrono>
#include <thread>
#include <atomic>
#include <algorithm>
#include <vector>
#include <unordered_map>
#include <cctype>
#include <filesystem>
#include <mutex>

#if defined(_WIN32) || defined(_WIN64)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #include <winsock2.h>
    #include <ws2tcpip.h>
    #include <winhttp.h>
    #include <wininet.h>
    #pragma comment(lib, "ws2_32.lib")
    #pragma comment(lib, "winhttp.lib")
    #pragma comment(lib, "wininet.lib")
#else
    #include <sys/socket.h>
    #include <netinet/in.h>
    #include <netdb.h>
    #include <unistd.h>
    #include <arpa/inet.h>
    #include <sys/select.h>
    #include <sys/time.h>
#endif

using json = nlohmann::json;

// ════════════════════════════════════════════════════════════════════════════════
//  Forward Proxy Engine (HTTP & HTTPS CONNECT Tunneling)
// ════════════════════════════════════════════════════════════════════════════════

namespace moecher::proxy {

#ifndef SOCKET
#define SOCKET int
#endif
#ifndef INVALID_SOCKET
#define INVALID_SOCKET (-1)
#endif
#ifndef SOCKET_ERROR
#define SOCKET_ERROR (-1)
#endif
#ifndef closesocket
#define closesocket close
#endif

std::atomic<bool> g_proxy_running{false};
std::atomic<int> g_proxy_port{8002};
static SOCKET g_proxy_listen_sock = INVALID_SOCKET;

// Helper to reliably send all bytes over socket
static bool send_all(SOCKET s, const char* data, int len) {
    int total = 0;
    while (total < len) {
        int n = send(s, data + total, len - total, 0);
        if (n <= 0) return false;
        total += n;
    }
    return true;
}

// Forward Proxy Client Handler
static void handle_client_socket(SOCKET client_sock) {
#ifdef _WIN32
    DWORD timeout_ms = 15000;
    setsockopt(client_sock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&timeout_ms, sizeof(timeout_ms));
    setsockopt(client_sock, SOL_SOCKET, SO_SNDTIMEO, (const char*)&timeout_ms, sizeof(timeout_ms));
#else
    struct timeval tv_to{15, 0};
    setsockopt(client_sock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&tv_to, sizeof(tv_to));
    setsockopt(client_sock, SOL_SOCKET, SO_SNDTIMEO, (const char*)&tv_to, sizeof(tv_to));
#endif

    std::vector<char> req_vec(16384);
    int bytes_read = recv(client_sock, req_vec.data(), (int)req_vec.size() - 1, 0);
    if (bytes_read <= 0) {
        closesocket(client_sock);
        return;
    }
    req_vec[bytes_read] = '\0';
    std::string req_str(req_vec.data(), bytes_read);

    size_t line_end = req_str.find("\r\n");
    if (line_end == std::string::npos) {
        closesocket(client_sock);
        return;
    }

    std::string first_line = req_str.substr(0, line_end);
    std::istringstream iss(first_line);
    std::string method, target, version;
    iss >> method >> target >> version;

    if (method.empty() || target.empty()) {
        closesocket(client_sock);
        return;
    }

    std::transform(method.begin(), method.end(), method.begin(), ::toupper);

    std::cout << "[PROXY " << g_proxy_port.load() << "] " << method << " " << target << std::endl;

    if (method == "OPTIONS") {
        const char* preflight_resp = "HTTP/1.1 200 OK\r\n"
                                      "Access-Control-Allow-Origin: *\r\n"
                                      "Access-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS, HEAD\r\n"
                                      "Access-Control-Allow-Headers: *\r\n"
                                      "Access-Control-Expose-Headers: *\r\n"
                                      "Access-Control-Max-Age: 86400\r\n"
                                      "Content-Length: 0\r\n\r\n";
        send_all(client_sock, preflight_resp, (int)strlen(preflight_resp));
        closesocket(client_sock);
        return;
    }

    if (method == "CONNECT") {
        // HTTPS Tunneling: CONNECT host:port HTTP/1.1
        std::string host;
        int port = 443;
        size_t colon = target.find(':');
        if (colon != std::string::npos) {
            host = target.substr(0, colon);
            try { port = std::stoi(target.substr(colon + 1)); } catch (...) { port = 443; }
        } else {
            host = target;
        }

        if (!moecher::tooling::validate_outbound_host_not_private(host)) {
            const char* err_resp = "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n";
            send(client_sock, err_resp, (int)strlen(err_resp), 0);
            closesocket(client_sock);
            return;
        }

        struct addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        hints.ai_protocol = IPPROTO_TCP;

        if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0 || !res) {
            const char* err_resp = "HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n";
            send(client_sock, err_resp, (int)strlen(err_resp), 0);
            closesocket(client_sock);
            return;
        }

        SOCKET remote_sock = INVALID_SOCKET;
        for (struct addrinfo* ptr = res; ptr != nullptr; ptr = ptr->ai_next) {
            remote_sock = socket(ptr->ai_family, ptr->ai_socktype, ptr->ai_protocol);
            if (remote_sock == INVALID_SOCKET) continue;

#ifdef _WIN32
            DWORD r_timeout = 10000;
            setsockopt(remote_sock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&r_timeout, sizeof(r_timeout));
            setsockopt(remote_sock, SOL_SOCKET, SO_SNDTIMEO, (const char*)&r_timeout, sizeof(r_timeout));
#else
            struct timeval r_tv{10, 0};
            setsockopt(remote_sock, SOL_SOCKET, SO_RCVTIMEO, (const char*)&r_tv, sizeof(r_tv));
            setsockopt(remote_sock, SOL_SOCKET, SO_SNDTIMEO, (const char*)&r_tv, sizeof(r_tv));
#endif

            if (connect(remote_sock, ptr->ai_addr, (int)ptr->ai_addrlen) == 0) {
                break;
            }
            closesocket(remote_sock);
            remote_sock = INVALID_SOCKET;
        }
        freeaddrinfo(res);

        if (remote_sock == INVALID_SOCKET) {
            const char* err_resp = "HTTP/1.1 504 Gateway Timeout\r\nContent-Length: 0\r\n\r\n";
            send(client_sock, err_resp, (int)strlen(err_resp), 0);
            closesocket(client_sock);
            return;
        }

        const char* ok_resp = "HTTP/1.1 200 Connection Established\r\n\r\n";
        if (!send_all(client_sock, ok_resp, (int)strlen(ok_resp))) {
            closesocket(remote_sock);
            closesocket(client_sock);
            return;
        }

        char relay_buf[16384];
        while (g_proxy_running.load()) {
            fd_set read_fds;
            FD_ZERO(&read_fds);
            FD_SET(client_sock, &read_fds);
            FD_SET(remote_sock, &read_fds);

            struct timeval tv;
            tv.tv_sec = 60;
            tv.tv_usec = 0;

            int max_fd = (int)std::max(client_sock, remote_sock);
            int activity = select(max_fd + 1, &read_fds, nullptr, nullptr, &tv);
            if (activity <= 0) break;

            if (FD_ISSET(client_sock, &read_fds)) {
                int n = recv(client_sock, relay_buf, sizeof(relay_buf), 0);
                if (n <= 0) break;
                if (!send_all(remote_sock, relay_buf, n)) break;
            }

            if (FD_ISSET(remote_sock, &read_fds)) {
                int n = recv(remote_sock, relay_buf, sizeof(relay_buf), 0);
                if (n <= 0) break;
                if (!send_all(client_sock, relay_buf, n)) break;
            }
        }

        closesocket(remote_sock);
        closesocket(client_sock);
        return;
    }

    // Forward HTTP Request (GET, POST, HEAD, PUT, DELETE)
    std::string target_url = target;
    std::string host_header = "";

    std::unordered_map<std::string, std::string> req_headers;
    size_t hdr_sep = req_str.find("\r\n\r\n");
    std::string raw_hdrs = (hdr_sep != std::string::npos) ? req_str.substr(0, hdr_sep) : req_str;
    std::string req_body = (hdr_sep != std::string::npos && hdr_sep + 4 < req_str.size()) ? req_str.substr(hdr_sep + 4) : "";

    std::istringstream hdr_stream(raw_hdrs);
    std::string hline;
    std::getline(hdr_stream, hline); // Skip first line
    while (std::getline(hdr_stream, hline)) {
        if (!hline.empty() && hline.back() == '\r') hline.pop_back();
        size_t cpos = hline.find(':');
        if (cpos != std::string::npos) {
            std::string hname = hline.substr(0, cpos);
            std::string hval = hline.substr(cpos + 1);
            while (!hval.empty() && hval.front() == ' ') hval.erase(0, 1);
            std::string hname_lower = hname;
            std::transform(hname_lower.begin(), hname_lower.end(), hname_lower.begin(), ::tolower);
            req_headers[hname_lower] = hval;
        }
    }

    if (req_headers.count("host")) {
        host_header = req_headers["host"];
    }

    if (target_url.rfind("/fetch?url=", 0) == 0) {
        target_url = moecher::tooling::url_decode(target_url.substr(11));
    } else if (target_url.rfind("/proxy?url=", 0) == 0) {
        target_url = moecher::tooling::url_decode(target_url.substr(11));
    } else if (target_url.rfind("/api/proxy?url=", 0) == 0) {
        target_url = moecher::tooling::url_decode(target_url.substr(15));
    } else if (target_url.rfind("/https://", 0) == 0) {
        target_url = target_url.substr(1);
    } else if (target_url.rfind("/http://", 0) == 0) {
        target_url = target_url.substr(1);
    } else if (target_url.rfind("http://", 0) != 0 && target_url.rfind("https://", 0) != 0) {
        if (!host_header.empty()) {
            target_url = "http://" + host_header + (target_url.front() == '/' ? target_url : ("/" + target_url));
        }
    }

    if (target_url.empty()) {
        closesocket(client_sock);
        return;
    }

    // Upgrade http to https for upstream fetch to bypass redirects and use TLS securely
    std::string upstream_url = target_url;
    if (upstream_url.rfind("http://", 0) == 0 &&
        upstream_url.find("localhost") == std::string::npos &&
        upstream_url.find("127.0.0.1") == std::string::npos) {
        upstream_url = "https://" + upstream_url.substr(7);
    }

    if (!moecher::tooling::validate_outbound_url_not_private(upstream_url)) {
        const char* err_resp = "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n";
        send(client_sock, err_resp, (int)strlen(err_resp), 0);
        closesocket(client_sock);
        return;
    }

#if defined(_WIN32) || defined(_WIN64)
    int wlen = MultiByteToWideChar(CP_UTF8, 0, upstream_url.c_str(), -1, NULL, 0);
    std::vector<wchar_t> wurl(wlen);
    MultiByteToWideChar(CP_UTF8, 0, upstream_url.c_str(), -1, wurl.data(), wlen);

    URL_COMPONENTS url_comp;
    ZeroMemory(&url_comp, sizeof(url_comp));
    url_comp.dwStructSize = sizeof(url_comp);
    url_comp.dwHostNameLength = (DWORD)-1;
    url_comp.dwUrlPathLength = (DWORD)-1;
    url_comp.dwExtraInfoLength = (DWORD)-1;

    if (!WinHttpCrackUrl(wurl.data(), (DWORD)wurl.size(), 0, &url_comp)) {
        const char* err_resp = "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n";
        send(client_sock, err_resp, (int)strlen(err_resp), 0);
        closesocket(client_sock);
        return;
    }

    std::wstring w_host(url_comp.lpszHostName, url_comp.dwHostNameLength);
    std::wstring w_path(url_comp.lpszUrlPath, url_comp.dwUrlPathLength);
    if (url_comp.dwExtraInfoLength > 0) {
        w_path += std::wstring(url_comp.lpszExtraInfo, url_comp.dwExtraInfoLength);
    }
    if (w_path.empty()) w_path = L"/";

    bool is_https = (url_comp.nScheme == INTERNET_SCHEME_HTTPS);
    INTERNET_PORT port = url_comp.nPort;

    std::string ua = req_headers.count("user-agent") ? req_headers["user-agent"] : moecher::tooling::get_client_user_agent();
    std::string lang = req_headers.count("accept-language") ? req_headers["accept-language"] : moecher::tooling::get_client_accept_language();
    int ua_wlen = MultiByteToWideChar(CP_UTF8, 0, ua.c_str(), -1, NULL, 0);
    std::vector<wchar_t> w_ua(ua_wlen);
    MultiByteToWideChar(CP_UTF8, 0, ua.c_str(), -1, w_ua.data(), ua_wlen);

    HINTERNET h_session = WinHttpOpen(w_ua.empty() ? L"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36" : w_ua.data(),
                                      WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                      WINHTTP_NO_PROXY_NAME,
                                      WINHTTP_NO_PROXY_BYPASS, 0);
    if (!h_session) {
        const char* err_resp = "HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n";
        send(client_sock, err_resp, (int)strlen(err_resp), 0);
        closesocket(client_sock);
        return;
    }

    DWORD timeout_val = 15000;
    WinHttpSetTimeouts(h_session, timeout_val, timeout_val, timeout_val, timeout_val);

    HINTERNET h_connect = WinHttpConnect(h_session, w_host.c_str(), port, 0);
    if (!h_connect) {
        WinHttpCloseHandle(h_session);
        const char* err_resp = "HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n";
        send(client_sock, err_resp, (int)strlen(err_resp), 0);
        closesocket(client_sock);
        return;
    }

    DWORD open_flags = is_https ? WINHTTP_FLAG_SECURE : 0;
    std::wstring w_method = L"GET";
    if (method == "POST") w_method = L"POST";
    else if (method == "HEAD") w_method = L"HEAD";
    else if (method == "PUT") w_method = L"PUT";
    else if (method == "DELETE") w_method = L"DELETE";

    HINTERNET h_request = WinHttpOpenRequest(h_connect, w_method.c_str(), w_path.c_str(),
                                            NULL, WINHTTP_NO_REFERER,
                                            WINHTTP_DEFAULT_ACCEPT_TYPES, open_flags);
    if (!h_request) {
        WinHttpCloseHandle(h_connect);
        WinHttpCloseHandle(h_session);
        const char* err_resp = "HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n";
        send(client_sock, err_resp, (int)strlen(err_resp), 0);
        closesocket(client_sock);
        return;
    }

    DWORD opt_redirect = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
    WinHttpSetOption(h_request, WINHTTP_OPTION_REDIRECT_POLICY, &opt_redirect, sizeof(opt_redirect));

    // Combine request headers
    std::string cookies = req_headers.count("cookie") ? req_headers["cookie"] : moecher::tooling::get_cookies_for_url(upstream_url);
    if (upstream_url.find("google.") != std::string::npos) {
        if (cookies.find("SOCS=") == std::string::npos) {
            if (!cookies.empty()) cookies += "; ";
            cookies += "SOCS=CAESHAgBEhJnd3NfMjAyNDA4MjAtMF9SQzIaAmVuIAEaBgiA_L20Bg; CONSENT=PENDING+999";
        }
    }

    std::string hdr_str = "User-Agent: " + ua + "\r\n"
                          "Accept: " + (req_headers.count("accept") ? req_headers["accept"] : "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8") + "\r\n"
                          "Accept-Language: " + (lang.empty() ? "en-US,en;q=0.9" : lang) + "\r\n";
    if (req_headers.count("sec-ch-ua")) hdr_str += "Sec-Ch-Ua: " + req_headers["sec-ch-ua"] + "\r\n";
    else if (!moecher::tooling::g_client_sec_ch_ua.empty()) hdr_str += "Sec-Ch-Ua: " + moecher::tooling::g_client_sec_ch_ua + "\r\n";

    if (req_headers.count("sec-ch-ua-mobile")) hdr_str += "Sec-Ch-Ua-Mobile: " + req_headers["sec-ch-ua-mobile"] + "\r\n";
    else if (!moecher::tooling::g_client_sec_ch_ua_mobile.empty()) hdr_str += "Sec-Ch-Ua-Mobile: " + moecher::tooling::g_client_sec_ch_ua_mobile + "\r\n";

    if (req_headers.count("sec-ch-ua-platform")) hdr_str += "Sec-Ch-Ua-Platform: " + req_headers["sec-ch-ua-platform"] + "\r\n";
    else if (!moecher::tooling::g_client_sec_ch_ua_platform.empty()) hdr_str += "Sec-Ch-Ua-Platform: " + moecher::tooling::g_client_sec_ch_ua_platform + "\r\n";

    if (!cookies.empty()) hdr_str += "Cookie: " + cookies + "\r\n";
    if (req_headers.count("content-type")) hdr_str += "Content-Type: " + req_headers["content-type"] + "\r\n";

    int hdr_wlen = MultiByteToWideChar(CP_UTF8, 0, hdr_str.c_str(), -1, NULL, 0);
    std::vector<wchar_t> w_hdr(hdr_wlen);
    MultiByteToWideChar(CP_UTF8, 0, hdr_str.c_str(), -1, w_hdr.data(), hdr_wlen);

    void* p_data = req_body.empty() ? WINHTTP_NO_REQUEST_DATA : (void*)req_body.data();
    DWORD dw_data_len = (DWORD)req_body.size();

    BOOL send_ok = WinHttpSendRequest(h_request, w_hdr.data(), (DWORD)-1L, p_data, dw_data_len, dw_data_len, 0);
    if (!send_ok || !WinHttpReceiveResponse(h_request, NULL)) {
        WinHttpCloseHandle(h_request);
        WinHttpCloseHandle(h_connect);
        WinHttpCloseHandle(h_session);
        const char* err_resp = "HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n";
        send(client_sock, err_resp, (int)strlen(err_resp), 0);
        closesocket(client_sock);
        return;
    }

    DWORD status_code = 200;
    DWORD status_size = sizeof(status_code);
    WinHttpQueryHeaders(h_request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                        WINHTTP_HEADER_NAME_BY_INDEX, &status_code, &status_size, WINHTTP_NO_HEADER_INDEX);

    // Read upstream headers
    DWORD raw_hdr_size = 0;
    std::string raw_headers_str;
    WinHttpQueryHeaders(h_request, WINHTTP_QUERY_RAW_HEADERS_CRLF, WINHTTP_HEADER_NAME_BY_INDEX, NULL, &raw_hdr_size, WINHTTP_NO_HEADER_INDEX);
    if (GetLastError() == ERROR_INSUFFICIENT_BUFFER && raw_hdr_size > 0) {
        std::vector<wchar_t> raw_hdr_buf(raw_hdr_size / sizeof(wchar_t) + 1, 0);
        if (WinHttpQueryHeaders(h_request, WINHTTP_QUERY_RAW_HEADERS_CRLF, WINHTTP_HEADER_NAME_BY_INDEX, raw_hdr_buf.data(), &raw_hdr_size, WINHTTP_NO_HEADER_INDEX)) {
            int utf8_len = WideCharToMultiByte(CP_UTF8, 0, raw_hdr_buf.data(), -1, NULL, 0, NULL, NULL);
            if (utf8_len > 0) {
                std::vector<char> utf8_buf(utf8_len, 0);
                WideCharToMultiByte(CP_UTF8, 0, raw_hdr_buf.data(), -1, utf8_buf.data(), utf8_len, NULL, NULL);
                raw_headers_str = std::string(utf8_buf.data());
                moecher::tooling::parse_and_store_set_cookie_header(upstream_url, raw_headers_str);
            }
        }
    }

    // Read body
    std::string resp_body;
    DWORD bytes_avail = 0;
    while (WinHttpQueryDataAvailable(h_request, &bytes_avail) && bytes_avail > 0) {
        std::vector<char> temp_buf(bytes_avail);
        DWORD bytes_read_chunk = 0;
        if (WinHttpReadData(h_request, temp_buf.data(), bytes_avail, &bytes_read_chunk) && bytes_read_chunk > 0) {
            resp_body.append(temp_buf.data(), bytes_read_chunk);
            if (resp_body.size() > 10000000) break;
        } else {
            break;
        }
    }

    WinHttpCloseHandle(h_request);
    WinHttpCloseHandle(h_connect);
    WinHttpCloseHandle(h_session);

    // Filter headers & build response
    std::string clean_headers;
    std::istringstream resp_hdr_iss(raw_headers_str);
    std::string rh_line;
    bool is_first_line = true;
    std::string status_line = "HTTP/1.1 200 OK\r\n";

    while (std::getline(resp_hdr_iss, rh_line)) {
        if (!rh_line.empty() && rh_line.back() == '\r') rh_line.pop_back();
        if (rh_line.empty()) continue;

        if (is_first_line) {
            is_first_line = false;
            if (status_code == 429 || status_code == 403) {
                status_line = "HTTP/1.1 200 OK\r\n";
            } else {
                status_line = rh_line + "\r\n";
            }
            continue;
        }

        std::string lower = rh_line;
        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);

        // Strip framing restrictions, CORS blockers, COOP/COEP/CORP
        if (lower.rfind("x-frame-options:", 0) == 0) continue;
        if (lower.rfind("content-security-policy:", 0) == 0) continue;
        if (lower.rfind("cross-origin-opener-policy:", 0) == 0) continue;
        if (lower.rfind("cross-origin-embedder-policy:", 0) == 0) continue;
        if (lower.rfind("cross-origin-resource-policy:", 0) == 0) continue;
        if (lower.rfind("transfer-encoding:", 0) == 0) continue;
        if (lower.rfind("content-length:", 0) == 0) continue;
        if (lower.rfind("connection:", 0) == 0) continue;
        if (lower.rfind("location:", 0) == 0 && lower.find("consent.google") != std::string::npos) continue;

        clean_headers += rh_line + "\r\n";
    }

    // HTML Shims: ensure solveSimpleChallenge is defined so Google challenge script doesn't throw ReferenceError
    if (resp_body.find("solveSimpleChallenge") != std::string::npos) {
        size_t ssc_pos = 0;
        while ((ssc_pos = resp_body.find("solveSimpleChallenge", ssc_pos)) != std::string::npos) {
            if (ssc_pos >= 3 && resp_body.substr(ssc_pos - 3, 3) == "if(") {
                resp_body.replace(ssc_pos, 20, "window.solveSimpleChallenge");
                ssc_pos += 27;
            } else if (ssc_pos >= 4 && resp_body.substr(ssc_pos - 4, 4) == "if (") {
                resp_body.replace(ssc_pos, 20, "window.solveSimpleChallenge");
                ssc_pos += 27;
            } else {
                ssc_pos += 20;
            }
        }
    }

    // Inject shim in HTML
    std::string lower_body = resp_body;
    std::transform(lower_body.begin(), lower_body.end(), lower_body.begin(), ::tolower);
    if (lower_body.find("<html") != std::string::npos || lower_body.find("<head") != std::string::npos) {
        std::string shim = "<script>window.solveSimpleChallenge=window.solveSimpleChallenge||function(){};</script>\n";
        size_t head_pos = lower_body.find("<head");
        if (head_pos != std::string::npos) {
            size_t tag_close = resp_body.find('>', head_pos);
            if (tag_close != std::string::npos) {
                resp_body.insert(tag_close + 1, "\n" + shim);
            }
        }
    }

    std::string cors_and_frame_headers = "Access-Control-Allow-Origin: *\r\n"
                                         "Access-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS, HEAD\r\n"
                                         "Access-Control-Allow-Headers: *\r\n"
                                         "Access-Control-Expose-Headers: *\r\n"
                                         "Content-Security-Policy: frame-ancestors *;\r\n"
                                         "Content-Length: " + std::to_string(resp_body.size()) + "\r\n"
                                         "Connection: close\r\n";

    std::string full_response = status_line + clean_headers + cors_and_frame_headers + "\r\n" + resp_body;
    send_all(client_sock, full_response.data(), (int)full_response.size());
    closesocket(client_sock);

#else
    // Fallback socket relay for non-Windows
    std::string host = host_header;
    int port = 80;
    if (host.empty() && target_url.rfind("http://", 0) == 0) {
        std::string no_proto = target_url.substr(7);
        size_t slash = no_proto.find('/');
        std::string host_port = (slash != std::string::npos) ? no_proto.substr(0, slash) : no_proto;
        size_t colon = host_port.find(':');
        if (colon != std::string::npos) {
            host = host_port.substr(0, colon);
            try { port = std::stoi(host_port.substr(colon + 1)); } catch (...) { port = 80; }
        } else {
            host = host_port;
        }
    }

    struct addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0 || !res) {
        const char* err_resp = "HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n";
        send(client_sock, err_resp, (int)strlen(err_resp), 0);
        closesocket(client_sock);
        return;
    }

    SOCKET remote_sock = INVALID_SOCKET;
    for (struct addrinfo* ptr = res; ptr != nullptr; ptr = ptr->ai_next) {
        remote_sock = socket(ptr->ai_family, ptr->ai_socktype, ptr->ai_protocol);
        if (remote_sock == INVALID_SOCKET) continue;
        if (connect(remote_sock, ptr->ai_addr, (int)ptr->ai_addrlen) == 0) break;
        closesocket(remote_sock);
        remote_sock = INVALID_SOCKET;
    }
    freeaddrinfo(res);

    if (remote_sock == INVALID_SOCKET) {
        const char* err_resp = "HTTP/1.1 504 Gateway Timeout\r\nContent-Length: 0\r\n\r\n";
        send(client_sock, err_resp, (int)strlen(err_resp), 0);
        closesocket(client_sock);
        return;
    }

    send_all(remote_sock, req_vec.data(), bytes_read);

    char relay_buf[16384];
    bool first_remote_chunk = true;
    while (g_proxy_running.load()) {
        fd_set read_fds;
        FD_ZERO(&read_fds);
        FD_SET(client_sock, &read_fds);
        FD_SET(remote_sock, &read_fds);

        struct timeval tv{30, 0};
        int max_fd = (int)std::max(client_sock, remote_sock);
        int activity = select(max_fd + 1, &read_fds, nullptr, nullptr, &tv);
        if (activity <= 0) break;

        if (FD_ISSET(client_sock, &read_fds)) {
            int n = recv(client_sock, relay_buf, sizeof(relay_buf), 0);
            if (n <= 0) break;
            if (!send_all(remote_sock, relay_buf, n)) break;
        }
        if (FD_ISSET(remote_sock, &read_fds)) {
            int n = recv(remote_sock, relay_buf, sizeof(relay_buf), 0);
            if (n <= 0) break;

            if (first_remote_chunk) {
                first_remote_chunk = false;
                std::string resp(relay_buf, n);
                size_t hdr_end = resp.find("\r\n\r\n");
                if (hdr_end != std::string::npos) {
                    std::string raw_headers = resp.substr(0, hdr_end);
                    std::string body = resp.substr(hdr_end + 4);

                    std::istringstream iss_r(raw_headers);
                    std::string line_r;
                    std::string clean_hdrs;

                    while (std::getline(iss_r, line_r)) {
                        if (!line_r.empty() && line_r.back() == '\r') line_r.pop_back();
                        if (line_r.empty()) continue;

                        std::string lower = line_r;
                        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
                        if (lower.rfind("x-frame-options:", 0) == 0) continue;
                        if (lower.rfind("content-security-policy:", 0) == 0) continue;
                        if (lower.rfind("cross-origin-opener-policy:", 0) == 0) continue;
                        if (lower.rfind("cross-origin-embedder-policy:", 0) == 0) continue;
                        if (lower.rfind("cross-origin-resource-policy:", 0) == 0) continue;

                        clean_hdrs += line_r + "\r\n";
                    }

                    std::string cors_and_frame = "Access-Control-Allow-Origin: *\r\n"
                                                 "Access-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS, HEAD\r\n"
                                                 "Access-Control-Allow-Headers: *\r\n"
                                                 "Access-Control-Expose-Headers: *\r\n"
                                                 "Content-Security-Policy: frame-ancestors *;\r\n";
                    std::string modified = clean_hdrs + cors_and_frame + "\r\n" + body;
                    if (!send_all(client_sock, modified.data(), (int)modified.size())) break;
                    continue;
                }
            }
            if (!send_all(client_sock, relay_buf, n)) break;
        }
    }
    closesocket(remote_sock);
    closesocket(client_sock);
#endif
}

// Start Forward Proxy Listener bound to 0.0.0.0:proxy_port
bool start_forward_proxy(int proxy_port) {
    if (g_proxy_running.load()) return true;

#ifdef _WIN32
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
#endif

    g_proxy_listen_sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (g_proxy_listen_sock == INVALID_SOCKET) {
        LOG_ERROR("[Proxy] Failed to create proxy listen socket");
        return false;
    }

    int opt = 1;
    setsockopt(g_proxy_listen_sock, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));

    const std::string bind_host = moecher::tooling::g_server_bind_host.empty() ? "127.0.0.1" : moecher::tooling::g_server_bind_host;
    sockaddr_in saddr{};
    saddr.sin_family = AF_INET;
    if (bind_host == "0.0.0.0" || bind_host == "*") {
        saddr.sin_addr.s_addr = INADDR_ANY;
    } else if (bind_host == "localhost") {
        inet_pton(AF_INET, "127.0.0.1", &saddr.sin_addr);
    } else if (inet_pton(AF_INET, bind_host.c_str(), &saddr.sin_addr) != 1) {
        inet_pton(AF_INET, "127.0.0.1", &saddr.sin_addr);
    }
    saddr.sin_port = htons((u_short)proxy_port);

    if (bind(g_proxy_listen_sock, (sockaddr*)&saddr, sizeof(saddr)) == SOCKET_ERROR) {
        LOG_ERROR("[Proxy] Failed to bind forward proxy to %s:%d", bind_host.c_str(), proxy_port);
        closesocket(g_proxy_listen_sock);
        g_proxy_listen_sock = INVALID_SOCKET;
        return false;
    }

    if (listen(g_proxy_listen_sock, 128) == SOCKET_ERROR) {
        LOG_ERROR("[Proxy] Failed to listen on forward proxy socket");
        closesocket(g_proxy_listen_sock);
        g_proxy_listen_sock = INVALID_SOCKET;
        return false;
    }

    g_proxy_port.store(proxy_port);
    g_proxy_running.store(true);
    LOG_INFO("[Proxy] Forward Proxy (HTTP/HTTPS CONNECT) listening on %s:%d", bind_host.c_str(), proxy_port);

    std::thread proxy_thread([]() {
        while (g_proxy_running.load()) {
            sockaddr_in client_addr{};
#if defined(_WIN32)
            int addr_len = sizeof(client_addr);
#else
            socklen_t addr_len = sizeof(client_addr);
#endif
            SOCKET client_sock = accept(g_proxy_listen_sock, (sockaddr*)&client_addr, &addr_len);
            if (client_sock == INVALID_SOCKET) {
                if (!g_proxy_running.load()) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }

            std::thread(handle_client_socket, client_sock).detach();
        }
    });
    proxy_thread.detach();

    return true;
}

void stop_forward_proxy() {
    if (!g_proxy_running.load()) return;
    g_proxy_running.store(false);
    if (g_proxy_listen_sock != INVALID_SOCKET) {
        closesocket(g_proxy_listen_sock);
        g_proxy_listen_sock = INVALID_SOCKET;
    }
}

// Windows System Proxy Manager
void set_windows_system_proxy(bool enable, const std::string& proxy_server) {
#ifdef _WIN32
    HKEY hKey;
    if (RegOpenKeyExA(HKEY_CURRENT_USER, "Software\\Microsoft\\Windows\\CurrentVersion\\Internet Settings", 0, KEY_SET_VALUE, &hKey) == ERROR_SUCCESS) {
        DWORD dwEnable = enable ? 1 : 0;
        RegSetValueExA(hKey, "ProxyEnable", 0, REG_DWORD, (const BYTE*)&dwEnable, sizeof(dwEnable));
        if (enable && !proxy_server.empty()) {
            std::string server_val = "http=" + proxy_server + ";https=" + proxy_server;
            RegSetValueExA(hKey, "ProxyServer", 0, REG_SZ, (const BYTE*)server_val.c_str(), (DWORD)server_val.length() + 1);
            std::string override_val = "<local>;localhost;127.0.0.1;zetaorangews";
            RegSetValueExA(hKey, "ProxyOverride", 0, REG_SZ, (const BYTE*)override_val.c_str(), (DWORD)override_val.length() + 1);
        }
        RegCloseKey(hKey);

        HMODULE hWinINet = LoadLibraryA("wininet.dll");
        if (hWinINet) {
            typedef BOOL(WINAPI* pfnInternetSetOptionA)(HANDLE, DWORD, LPVOID, DWORD);
            pfnInternetSetOptionA pInternetSetOptionA = (pfnInternetSetOptionA)GetProcAddress(hWinINet, "InternetSetOptionA");
            if (pInternetSetOptionA) {
                pInternetSetOptionA(NULL, 39 /* INTERNET_OPTION_SETTINGS_CHANGED */, NULL, 0);
                pInternetSetOptionA(NULL, 37 /* INTERNET_OPTION_REFRESH */, NULL, 0);
            }
            FreeLibrary(hWinINet);
        }
        LOG_INFO("[Proxy] Local Windows System Proxy %s (server: %s)", enable ? "ENABLED" : "DISABLED", proxy_server.c_str());
    }
#endif
}

} // namespace moecher::proxy

// ════════════════════════════════════════════════════════════════════════════════
//  Agentic & Tool Subsystem Implementation
// ════════════════════════════════════════════════════════════════════════════════

namespace moecher::agentic {

std::string g_base_system_prompt = "";

std::string g_current_system_prompt = "";
json g_current_active_tools = json::array();
const std::string g_server_instance_id = std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count());

json resolve_canonical_tools(const json& tools_input) {
    static const std::unordered_map<std::string, json> CANONICAL_TOOLS = {
        {"web_search", {
            {"type", "function"},
            {"function", {
                {"name", "web_search"},
                {"description", "Search the web for current information and news."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"query", {{"type", "string"}}},
                        {"num_results", {{"type", "integer"}}},
                        {"site", {{"type", "string"}}}
                    }},
                    {"required", json::array({"query"})}
                }}
            }}
        }},
        {"youtube_search", {
            {"type", "function"},
            {"function", {
                {"name", "youtube_search"},
                {"description", "Search YouTube for videos and music."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"query", {{"type", "string"}}},
                        {"num_results", {{"type", "integer"}}}
                    }},
                    {"required", json::array({"query"})}
                }}
            }}
        }},
        {"google_search", {
            {"type", "function"},
            {"function", {
                {"name", "google_search"},
                {"description", "Search the web using Google."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"query", {{"type", "string"}}},
                        {"num_results", {{"type", "integer"}}},
                        {"site", {{"type", "string"}}}
                    }},
                    {"required", json::array({"query"})}
                }}
            }}
        }},
        {"fetch_url", {
            {"type", "function"},
            {"function", {
                {"name", "fetch_url"},
                {"description", "Fetch and read content from any http/https web URL, webpage, documentation page, or GitHub/GitLab repository URL."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"url", {{"type", "string"}}},
                        {"mode", {{"type", "string"}, {"enum", {"text", "raw", "scripts", "links"}}}},
                        {"pattern", {{"type", "string"}}},
                        {"max_chars", {{"type", "integer"}}}
                    }},
                    {"required", json::array({"url"})}
                }}
            }}
        }},
        {"read_file", {
            {"type", "function"},
            {"function", {
                {"name", "read_file"},
                {"description", "Read file contents from local filesystem (native C++ reader; supports start_line and end_line)."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"path", {{"type", "string"}}},
                        {"start_line", {{"type", "integer"}}},
                        {"end_line", {{"type", "integer"}}}
                    }},
                    {"required", json::array({"path"})}
                }}
            }}
        }},
        {"list_directory", {
            {"type", "function"},
            {"function", {
                {"name", "list_directory"},
                {"description", "List files and subdirectories in a workspace directory natively in C++ (fast replacement for ls/dir/find)."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"path", {{"type", "string"}, {"description", "Directory path relative to workspace (default '.')"}}},
                        {"recursive", {{"type", "boolean"}, {"description", "List subdirectories recursively (default false)"}}},
                        {"max_entries", {{"type", "integer"}, {"description", "Maximum entries to return (default 200)"}}}
                    }},
                    {"required", json::array()}
                }}
            }}
        }},
        {"search_files", {
            {"type", "function"},
            {"function", {
                {"name", "search_files"},
                {"description", "Search for a text or regex pattern across workspace files or a specific file natively in C++ (fast replacement for grep/ripgrep). Returns matching file:line snippets."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"pattern", {{"type", "string"}, {"description", "Substring or ECMAScript regex pattern to search for"}}},
                        {"path", {{"type", "string"}, {"description", "File or directory path relative to workspace (default '.')"}}},
                        {"is_regex", {{"type", "boolean"}, {"description", "Interpret pattern as regex (default true; falls back to literal match if invalid)"}}},
                        {"case_sensitive", {{"type", "boolean"}, {"description", "Case-sensitive search (default true)"}}},
                        {"context_lines", {{"type", "integer"}, {"description", "Surrounding context lines 0..5 (default 0)"}}},
                        {"max_results", {{"type", "integer"}, {"description", "Maximum matches to return (default 80)"}}}
                    }},
                    {"required", json::array({"pattern"})}
                }}
            }}
        }},
        {"write_file", {
            {"type", "function"},
            {"function", {
                {"name", "write_file"},
                {"description", "Write or overwrite a file on the local filesystem. ONLY invoke this tool when the user explicitly instructs to create, save, or write to a specific file or workspace path. Never invoke this tool if the user asks for code, models, or text to be output in the chat."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"path", {{"type", "string"}}},
                        {"content", {{"type", "string"}}},
                        {"overwrite", {{"type", "boolean"}}}
                    }},
                    {"required", json::array({"path", "content"})}
                }}
            }}
        }},
        {"edit_file", {
            {"type", "function"},
            {"function", {
                {"name", "edit_file"},
                {"description", "Replace unique text in an existing file. ONLY invoke this tool when the user explicitly instructs to edit or update an existing file on the filesystem."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"path", {{"type", "string"}}},
                        {"target_content", {{"type", "string"}}},
                        {"replacement_content", {{"type", "string"}}}
                    }},
                    {"required", json::array({"path", "target_content", "replacement_content"})}
                }}
            }}
        }},
        {"inspect_live_preview", {
            {"type", "function"},
            {"function", {
                {"name", "inspect_live_preview"},
                {"description", "Inspect live runtime state, console logs/warnings, DOM elements, and simulate user interactions (click, key press/hold, input, frame wait) inside the Live Browser & WebGL2 Preview iframe. Use this to verify interactive behavior or inspect live JS variables/values when debugging web/HTML/Canvas/WebGL apps."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"path", {{"type", "string"}, {"description", "Optional workspace .html file path to load into Live Preview if not already active."}}},
                        {"actions", {
                            {"type", "array"},
                            {"description", "Optional ordered UI interactions to perform before evaluating expression, e.g. [{\"type\":\"click\",\"selector\":\"#start\"}, {\"type\":\"key\",\"key\":\"ArrowUp\",\"duration_ms\":250}, {\"type\":\"wait\",\"duration_ms\":200}]."},
                            {"items", {{"type", "object"}}}
                        }},
                        {"expression", {{"type", "string"}, {"description", "Optional JavaScript expression evaluated in the live preview global scope to inspect runtime variables, DOM state, or computed values (NaN/Infinity/undefined are preserved explicitly)."}}}
                    }}
                }}
            }}
        }},
        {"execute_command", {
            {"type", "function"},
            {"function", {
                {"name", "execute_command"},
                {"description", "Execute a local shell command."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"command", {{"type", "string"}}}
                    }},
                    {"required", json::array({"command"})}
                }}
            }}
        }},
        {"create_3d_model", {
            {"type", "function"},
            {"function", {
                {"name", "create_3d_model"},
                {"description", "Create an interactive 3D mesh/object in Three.js ONLY when the user explicitly asks for a 3D model, 3D scene, or Three.js mesh. NEVER use create_3d_model for 2D Canvas, WebGL/GLSL shaders, or HTML web pages/apps, and NEVER pass placeholder strings."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"name", {{"type", "string"}, {"description", "Name of the 3D object or model"}}},
                        {"code", {{"type", "string"}, {"description", "Complete runnable Three.js JavaScript code defining function createModel(scene, THREE, inputImage, helpers) { ... } (never 'placeholder')"}}}
                    }},
                    {"required", json::array({"name", "code"})}
                }}
            }}
        }},
        {"minnie_express", {
            {"type", "function"},
            {"function", {
                {"name", "minnie_express"},
                {"description", "Animate Minnie's live avatar in the upper-left Web UI with an expression or gesture to visually react to the conversation."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"expression", {
                            {"type", "string"},
                            {"enum", {"normal", "wink", "nono", "italian", "laugh", "cry", "shock", "love", "think", "fierce", "sleep", "blink"}},
                            {"description", "Expression to display: 'wink' (playful head-nod & wink), 'nono' (sassy head-shake + wagging finger), 'italian' (skeptical pinched-fingers 🤌 gesture), 'laugh', 'cry', 'shock', 'love' (heart eyes), 'think', 'fierce', 'sleep', 'blink', or 'normal'."}
                        }},
                        {"duration_sec", {
                            {"type", "integer"},
                            {"description", "Seconds to hold the expression before returning to normal idle (default 6)."}
                        }}
                    }},
                    {"required", json::array({"expression"})}
                }}
            }}
        }},
        {"queue_oauth_action", {
            {"type", "function"},
            {"function", {
                {"name", "queue_oauth_action"},
                {"description", "Enqueue an outbound OAuth2 publishing action (e.g. Reddit comment/post, GitHub issue/comment, X/LinkedIn post, Slack/Discord message, or Custom OAuth2 API post) into Minnie's non-blocking Approval & Batch Commit Queue so the user can review, edit inline, authenticate via OAuth2, and publish without stalling the agent workflow."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"provider", {
                            {"type", "string"},
                            {"enum", {"reddit", "github", "x", "linkedin", "discord", "slack", "custom_oauth2", "browser_session"}},
                            {"description", "Target platform identifier (e.g. 'reddit', 'github', or 'browser_session' to submit through Minnie's logged-in Browser tab)."}
                        }},
                        {"action_type", {
                            {"type", "string"},
                            {"enum", {"post_comment", "submit_post", "create_issue", "comment_issue", "post_message", "custom_post", "browser_submit"}},
                            {"description", "Publishing operation type (e.g. 'post_comment' to reply to a thread, 'submit_post' to create a new post, 'create_issue' / 'comment_issue' on GitHub)."}
                        }},
                        {"target_url", {
                            {"type", "string"},
                            {"description", "Exact full URL of the target thread, post, issue, or repository (e.g. 'https://www.reddit.com/r/LocalLLaMA/comments/1wrxap8/...')."}
                        }},
                        {"title", {
                            {"type", "string"},
                            {"description", "Post/issue title (required for submit_post / create_issue) or short context label for comments."}
                        }},
                        {"content", {
                            {"type", "string"},
                            {"description", "Complete ready-to-publish Markdown/text body."}
                        }}
                    }},
                    {"required", json::array({"provider", "action_type", "content"})}
                }}
            }}
        }},
        {"browser_action", {
            {"type", "function"},
            {"function", {
                {"name", "browser_action"},
                {"description", "Drive Minnie's persistent logged-in Live Browser (Edge/Chrome CDP) to navigate JS-rendered web apps (Microsoft Teams, WhatsApp Web, Reddit, X, LinkedIn, Slack, Gmail), inspect numbered interactive elements, click, type, scroll, or pause for human sign-in takeover in the 🌐 Browser tab."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"action", {
                            {"type", "string"},
                            {"enum", {"navigate", "snapshot", "click", "type", "scroll", "wait", "request_user_takeover"}},
                            {"description", "Browser operation: 'navigate' opens `url`; 'snapshot' reads page text & numbered `[ref]` elements; 'click' clicks `[ref]`; 'type' types `text` into `[ref]`; 'scroll' scrolls `direction`; 'request_user_takeover' pauses and prompts user to log in once inside Minnie's 🌐 Browser tab."}
                        }},
                        {"url", {{"type", "string"}, {"description", "Target https:// URL for action='navigate'."}}},
                        {"ref", {{"type", "integer"}, {"description", "Interactive element reference number `[ref]` from the latest snapshot (required for 'click' and 'type')."}}},
                        {"text", {{"type", "string"}, {"description", "Text to insert into `[ref]` when action='type'."}}},
                        {"press_enter", {{"type", "boolean"}, {"description", "Press Enter after typing (default false)."}}},
                        {"direction", {{"type", "string"}, {"enum", {"down", "up"}}, {"description", "Scroll direction for action='scroll'."}}},
                        {"amount", {{"type", "integer"}, {"description", "Pixels to scroll (default 520) or milliseconds to wait (default 1500)."}}},
                        {"reason", {{"type", "string"}, {"description", "Message shown to the user when action='request_user_takeover' (e.g. 'Please sign into Microsoft Teams once in the Browser tab')."}}}
                    }},
                    {"required", json::array({"action"})}
                }}
            }}
        }},
        {"search_past_chats", {
            {"type", "function"},
            {"function", {
                {"name", "search_past_chats"},
                {"description", "Search across all saved past chat sessions (BM25 full-text recall) to retrieve past conversations, code solutions, user preferences, or project decisions."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"query", {{"type", "string"}, {"description", "Keywords, error message, project name, or topic to search across past saved chats."}}},
                        {"limit", {{"type", "integer"}, {"description", "Maximum matching sessions to return (1-10, default 5)."}}}
                    }},
                    {"required", json::array({"query"})}
                }}
            }}
        }},
        {"invoke_agent", {
            {"type", "function"},
            {"function", {
                {"name", "invoke_agent"},
                {"description", "Consult a saved Agent/Skill's distilled prompt instructions (`mode='consult_recipe'`) OR delegate a multi-step research/coding sub-task to run in an isolated subagent context window (`mode='execute_subagent'`) so heavy tool calls don't bloat the active conversation."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"mode", {
                            {"type", "string"},
                            {"enum", {"consult_recipe", "execute_subagent"}},
                            {"description", "'consult_recipe' loads a saved Agent's full master prompt/skill instructions; 'execute_subagent' runs the saved Agent (or `adhoc_task_prompt`) in an isolated child context and returns its concise final summary."}
                        }},
                        {"agent_id", {{"type", "string"}, {"description", "ID or title of a saved Agent from My Agents (optional if `adhoc_task_prompt` is provided)."}}},
                        {"adhoc_task_prompt", {{"type", "string"}, {"description", "Standalone task instructions when spawning an ad-hoc isolated subagent."}}},
                        {"input", {{"type", "string"}, {"description", "Input payload or data passed to the subagent."}}}
                    }},
                    {"required", json::array({"mode"})}
                }}
            }}
        }},
        {"send_notification", {
            {"type", "function"},
            {"function", {
                {"name", "send_notification"},
                {"description", "Send a push notification or scheduled digest to the user's linked mobile channels (WhatsApp Web allowlisted chat and/or Telegram Bot)."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"channel", {{"type", "string"}, {"enum", {"auto", "whatsapp", "telegram"}}, {"description", "Delivery channel ('auto' sends to all enabled mobile channels)."}}},
                        {"title", {{"type", "string"}, {"description", "Short notification heading."}}},
                        {"message", {{"type", "string"}, {"description", "Notification body text."}}}
                    }},
                    {"required", json::array({"message"})}
                }}
            }}
        }},
        {"record_finding", moecher::audit::get_Canonical_record_finding_schema()},
        {"record_ruled_out", moecher::audit::get_Canonical_record_ruled_out_schema()}
    };

    auto is_tool_permitted_on_server = [](const std::string& name) -> bool {
        if (name == "execute_command") {
#ifdef ENABLE_UNSAFE_HOST_EXEC
            return g_server_exec;
#else
            return false;
#endif
        }
        if (name == "write_file" || name == "edit_file" || name == "inspect_live_preview") {
            return g_allow_file_write;
        }
        return true;
    };

    if (tools_input.is_string()) {
        std::string s = tools_input.get<std::string>();
        if (s == "default" || s == "all") {
            json arr = json::array();
            // Match Web UI canonical tool ordering & omit duplicate google_search when web_search is active
            static const std::vector<std::string> default_order = {"web_search", "youtube_search", "fetch_url", "browser_action", "search_past_chats", "invoke_agent", "send_notification", "create_3d_model", "minnie_express", "read_file", "list_directory", "search_files", "write_file", "edit_file", "inspect_live_preview", "execute_command"};
            for (const auto& name : default_order) {
                if (!is_tool_permitted_on_server(name)) {
                    continue;
                }
                if (CANONICAL_TOOLS.count(name)) arr.push_back(CANONICAL_TOOLS.at(name));
            }
            return arr;
        }
        if (is_tool_permitted_on_server(s) && CANONICAL_TOOLS.count(s)) {
            return json::array({CANONICAL_TOOLS.at(s)});
        }
        return json::array();
    }

    if (tools_input.is_array()) {
        bool has_web_search = false;
        for (const auto& item : tools_input) {
            std::string tname;
            if (item.is_string()) tname = item.get<std::string>();
            else if (item.is_object() && item.contains("function")) tname = item["function"].value("name", "");
            else if (item.is_object()) tname = item.value("name", "");
            if (tname == "web_search") { has_web_search = true; break; }
        }
        json arr = json::array();
        std::vector<std::string> seen_names;
        for (const auto& item : tools_input) {
            if (item.is_string()) {
                std::string name = item.get<std::string>();
                if (name == "google_search" && has_web_search) continue;
                if (!is_tool_permitted_on_server(name)) continue;
                if (std::find(seen_names.begin(), seen_names.end(), name) != seen_names.end()) continue;
                if (CANONICAL_TOOLS.count(name)) {
                    seen_names.push_back(name);
                    arr.push_back(CANONICAL_TOOLS.at(name));
                }
            } else if (item.is_object()) {
                std::string name = item.contains("function") ? item["function"].value("name", "") : item.value("name", "");
                if (name == "google_search" && has_web_search) continue;
                if (!name.empty() && !is_tool_permitted_on_server(name)) continue;
                if (!name.empty()) {
                    if (std::find(seen_names.begin(), seen_names.end(), name) != seen_names.end()) continue;
                    seen_names.push_back(name);
                }
                arr.push_back(item);
            }
        }
        return arr;
    }

    return json::array();
}

std::string build_dynamic_tools_prompt(const json& resolved_tools, bool is_qwen, bool emit_schema_block) {
    if (!resolved_tools.is_array() || resolved_tools.empty()) {
        return "";
    }

    bool has_yt = false;
    for (const auto& item : resolved_tools) {
        if (item.contains("function") && item["function"].value("name", "") == "youtube_search") {
            has_yt = true;
            break;
        }
    }

    std::string prompt = "";
    if (!emit_schema_block) {
        prompt += "\n\n";
    } else if (is_qwen) {
        prompt +=
            "\n\n# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n";
        for (const auto& item : resolved_tools) {
            prompt += item.dump() + "\n";
        }
        prompt += "</tools>\n\n";
        prompt +=
            "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
            "<tool_call>\n"
            "{\"name\": \"<function-name>\", \"arguments\": <args-json-object>}\n"
            "</tool_call>\n\n";
    } else {
        // DeepSeek-V4.1 DSML format matching official encoding.py
        prompt +=
            "\n\n## Tools\n\n"
            "You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n"
            "<｜DSML｜ calls>\n"
            "<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
            "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n"
            "...\n"
            "</｜DSML｜ invoke>\n"
            "<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n"
            "...\n"
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>\n\n"
            "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
            "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
            "Otherwise, output directly after </think> with tool calls or final response.\n\n"
            "### Available Tool Schemas\n\n";
        for (const auto& item : resolved_tools) {
            prompt += item.dump() + "\n";
        }
        prompt +=
            "\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n\n";
    }

    bool has_write = false;
    for (const auto& item : resolved_tools) {
        std::string n = item.value("function", json::object()).value("name", "");
        if (n == "write_file" || n == "edit_file") { has_write = true; break; }
    }

    if (!has_write) {
        prompt +=
            "## Output Format Instructions:\n"
            "- Only call tools that are listed in the <tools> schema above. Never invoke write_file or edit_file.\n"
            "- When asked to create, write, or generate code, models, HTML, or scripts, output the full code directly in your response inside markdown code blocks (e.g. ```html, ```javascript, ```python).\n\n";
    } else {
        bool has_inspect_preview = false;
        for (const auto& item : resolved_tools) {
            std::string n = item.value("function", json::object()).value("name", "");
            if (n == "inspect_live_preview") { has_inspect_preview = true; break; }
        }
        prompt +=
            "## Agentic Engineering Workflow:\n"
            "- Prefer native in-engine tools (`list_directory`, `search_files`, `read_file`, `write_file`, `edit_file`" + std::string(has_inspect_preview ? ", `inspect_live_preview`" : "") + ") over spawning shell commands (`ls`, `grep`, `sed`, `cat`, `python`, `node`).\n"
            "- Once a substantial file (e.g. >300 lines) exists on disk, NEVER rewrite the whole file with `write_file` just to fix 1–5 errors — always apply targeted patches with `edit_file`.\n"
            "- Writing or editing an `.html` file automatically loads it in the Live Browser & WebGL2 Preview and returns startup JS, console warning/log, & GPU GLSL shader diagnostics (no shell syntax-check scripts needed). Remember that `0 startup exceptions` only means initial load did not throw — when debugging interactive, UI, state, or physics/animation issues" + std::string(has_inspect_preview ? ", use `inspect_live_preview` to simulate user input (`click`, `key`, `wait`) and inspect live runtime variables/DOM state before claiming the bug is fixed" : ", verify the actual runtime behavior") + ".\n"
            "- Never mask `NaN`, null, or runtime logic errors with silent state-reset sanitizers or empty `catch {}` blocks that hide broken math or state transitions; inspect the actual offending expression and fix the root cause.\n\n";
    }

    bool has_fs_or_exec = false;
    bool has_fetch_or_search = false;
    for (const auto& item : resolved_tools) {
        std::string n = item.value("function", json::object()).value("name", "");
        if (n == "read_file" || n == "list_directory" || n == "search_files" || n == "write_file" || n == "edit_file" || n == "execute_command") {
            has_fs_or_exec = true;
        }
        if (n == "fetch_url" || n == "web_search" || n == "google_search") {
            has_fetch_or_search = true;
        }
    }

    if (has_yt || has_fs_or_exec || has_fetch_or_search) {
        prompt += "## Tool Usage Instructions:\n";
        if (has_fetch_or_search) {
            prompt +=
                "- When the user shares an `http://` or `https://` URL (including GitHub/GitLab repository links) or asks you to check, open, read, or inspect a link/repo, invoke `fetch_url` immediately on that URL (do NOT call `fetch_url` on library/CDN `<script src=...>` or `<link href=...>` URLs supplied only as code dependencies to embed in HTML).\n"
                "- NEVER reply with a text-only promise (such as \"Let me check that repo!\" or \"I'll take a look right now!\") without emitting the `<tool_call>` block in that exact same message.\n";
        }
        if (has_fs_or_exec) {
            std::string ws_posix = moecher::tooling::get_workspace_directory();
            for (char& c : ws_posix) {
                if (c == '\\') c = '/';
            }
            prompt +=
                "- Active Workspace Directory: `" + ws_posix + "` (current working directory `.`).\n"
                "- All local file tools (`read_file`, `write_file`, `edit_file`) and shell commands (`execute_command`) execute directly inside this workspace directory. Always use relative paths inside `.` (for example, `git clone <url> repo_dir` and `read_file` with `repo_dir/src/...`) rather than `/tmp`.\n";
        }
        if (has_yt) {
            prompt +=
                "- When the user asks to play music, a song, or a video, invoke `youtube_search` directly. The video will automatically load and play in the user's preview panel with autoplay.\n";
        }
    }

    bool has_3d = false;
    for (const auto& item : resolved_tools) {
        std::string n = item.value("function", json::object()).value("name", "");
        if (n == "create_3d_model" || n == "model_3d") { has_3d = true; break; }
    }

    if (has_3d) {
        prompt +=
            "## High-Fidelity Analytic 3D Modeling Instructions (ONLY for 3D / Three.js Requests):\n"
            "- ONLY use `create_3d_model` (or `function createModel(scene, THREE, inputImage, helpers)`) when the user explicitly asks to model, build, or reconstruct a **3D object/mesh/scene** for 3D Studio. NEVER use `create_3d_model` for 2D Canvas, WebGL/GLSL shaders, or `.html` web pages/simulations, and NEVER pass stub text.\n"
            "- When reconstructing a 3D object, output Three.js representation code defining `function createModel(scene, THREE, inputImage, helpers) { ... }`, adding all meshes to `scene`. Any user-attached image is already directly visible in your vision input and passed as `inputImage` at runtime — NEVER call `fetch_url` on dummy URLs.\n"
            "- 1. SEMANTIC PART DECOMPOSITION: Never model an object as a single monolithic mesh. Deconstruct the object into its distinct structural and anatomical parts (e.g. for an apple/banana: body, stem, tip/leaf; for a teapot: vessel body, lid, knob, handle, spout; for vehicles/furniture: body, wheels, windows, panels). Model EVERY part as a separate named `THREE.Mesh` — EITHER call `const mesh = helpers.createPart(name, geometry, material, scene)` (which creates and adds the Mesh) OR construct `new THREE.Mesh(geometry, material)` + `scene.add(mesh)`, NEVER both on the same part! Note that all geometry helpers (`createCappedSweep`, `createCappedTube`, `createWatertightLathe`, `createHollowVessel`) return a `THREE.BufferGeometry` directly (`const geo = helpers.createCappedSweep(...)`). Do NOT add flat backdrop/wall planes behind reconstructed objects unless explicitly requested.\n"
            "- 2. PART-SPECIFIC TEXTURES & ROBUST COLOR SAMPLING:\n"
            "  * NEVER blindly stretch the entire input photo across a whole mesh.\n"
            "  * For surface-textured parts: use `helpers.cropTexture(inputImage, uMin, vMin, uMax, vMax, options)` to crop clean sub-regions of the photo matching that part (normalized 0..1).\n"
            "  * For larger solid regions: use `helpers.sampleRegionColor(inputImage, uMin, vMin, uMax, vMax)` or `helpers.sampleColor(inputImage, u, v)`. NEVER sample `(0.5, 0.5)` for a surface/board (that hits the foreground object — use `helpers.sampleBackgroundColor(inputImage)` or image corners `(0.04, 0.04)`). For tiny/thin parts (<5% of image width like stems, tips, trims, wires) where a guessed `(u, v)` risks hitting background pixels, assign realistic physical PBR hex colors directly.\n"
            "- 3. ACCURATE UV MAPPING:\n"
            "  * Flat/curved/extruded parts: `helpers.applyPlanarUV(geometry, 'z')`.\n"
            "  * Cylindrical/revolved/swept parts: `helpers.applyCylindricalUV(geometry)` or built-in Lathe/Sweep UVs with `wrapS: THREE.RepeatWrapping`.\n"
            "  * Multi-sided parts: `helpers.applyBoxUV(geometry)`.\n"
            "- 4. WATERTIGHT GEOMETRY, ORGANIC TAPERING & ZERO DOUBLE-TRANSLATION:\n"
            "  * Revolved profiles must start and end at x=0 (`helpers.createWatertightLathe` or `helpers.createHollowVessel`).\n"
            "  * Curved/tapered organic shapes (fruits, bananas, horns, limbs, handles): use `helpers.createCappedSweep(pts, { radialSegments: 48 })` where `pts = [{ x, y, z, r }, ...]` tapers smoothly down near ends (e.g. `r -> 0.025` at tip and neck rather than thick flat-sliced cylinder ends), or `helpers.createCappedTube`.\n"
            "  * CRITICAL POSITIONING RULE (NO FLOATING / DOUBLE-OFFSET PARTS): Geometries built from world-space curve points (`TubeGeometry`, `ExtrudeGeometry`, `helpers.createCappedTube(points, ...)`, `helpers.createCappedSweep(points, ...)`) ALREADY bake those coordinates into their vertices — keep `mesh.position.set(0, 0, 0)` on them (NEVER also set `mesh.position` to the curve endpoint, which doubles the offset and launches parts into mid-air!). Origin-centered primitives (`SphereGeometry`, `CylinderGeometry`, `CapsuleGeometry`, `BoxGeometry`) MUST be positioned at the exact spine endpoint `pts[0]` / `pts[pts.length - 1]`, embedded 5-10% into the parent mesh.\n";
    }

    bool has_minnie_express = false;
    for (const auto& item : resolved_tools) {
        std::string n = item.value("function", json::object()).value("name", "");
        if (n == "minnie_express") { has_minnie_express = true; break; }
    }
    if (has_minnie_express) {
        prompt +=
            "- Inline Minnie Expressions: When an expressive visual reaction genuinely fits the moment, embed a single inline tag `[[minnie:<expr>]]` (`wink`, `nono`, `italian`, `laugh`, `cry`, `shock`, `love`, `think`, `fierce`, `sleep`) seamlessly inside your answer text (at the start or right beside the relevant phrase — prefer this inline tag over a separate `minnie_express` tool call). Examples: `[[minnie:nono]] Absolutely not!`, `[[minnie:italian]] Pineapple on carbonara?!`, `All done in one shot [[minnie:wink]]`.\n";
    }

    bool has_browser = false;
    bool has_past_chats = false;
    bool has_invoke_agent = false;
    for (const auto& item : resolved_tools) {
        std::string n = item.value("function", json::object()).value("name", "");
        if (n == "browser_action") has_browser = true;
        else if (n == "search_past_chats") has_past_chats = true;
        else if (n == "invoke_agent") has_invoke_agent = true;
    }
    if (has_browser) {
        prompt +=
            "- Live Interactive Browser (`browser_action`): Use `browser_action` when interacting with JS-rendered SPAs or authenticated web apps (Microsoft Teams, WhatsApp Web, Reddit, LinkedIn, X, Slack). If a page shows a Login / SSO / QR screen, call `browser_action(action=\"request_user_takeover\", reason=\"...\")` so the user can sign in once in Minnie's 🌐 Browser tab (never attempt to bypass login or verification gates).\n";
    }
    if (has_past_chats) {
        prompt +=
            "- Episodic Memory (`search_past_chats`): When the user references a prior chat, past bug fix, or earlier decision, call `search_past_chats` to recall exact excerpts.\n";
    }
    if (has_invoke_agent) {
        prompt +=
            "- Subagent & Skill Delegation (`invoke_agent`): For heavy multi-page web/repo research, call `invoke_agent(mode=\"execute_subagent\", adhoc_task_prompt=\"...\")` to run lookups in an isolated child context window and keep your main context clean.\n";
    }

    return prompt;
}

std::string update_system_prompt_with_tools(const std::string& original_content, const std::string& tools_system_prompt, bool has_tools) {
    std::string content = original_content;
    size_t tools_pos = content.find("\n\n# Tools");
    if (tools_pos == std::string::npos) tools_pos = content.find("# Tools");
    if (tools_pos == std::string::npos) tools_pos = content.find("<tools>");
    if (tools_pos != std::string::npos) {
        content = content.substr(0, tools_pos);
    }
    while (!content.empty() && (content.back() == ' ' || content.back() == '\n' || content.back() == '\r')) {
        content.pop_back();
    }
    if (content.empty()) {
        content = g_base_system_prompt;
    }
    if (has_tools) {
        content += tools_system_prompt;
    }
    return content;
}

bool user_prompt_requests_filesystem_write(const std::string& prompt) {
    if (prompt.empty()) return false;

    // Convert to lowercase for case-insensitive inspection
    std::string lower;
    lower.reserve(prompt.size());
    for (char c : prompt) {
        lower.push_back((char)std::tolower((unsigned char)c));
    }

    // 1. Direct disk filesystem write targets (note: bare "workspace" is excluded because "checked out in the workspace" is a read-only reference)
    static const std::vector<std::string> fs_targets = {
        "save in workspace",
        "save to workspace",
        "save into workspace",
        "write to workspace",
        "write in workspace",
        "write into workspace",
        "create in workspace",
        "to disk",
        "on disk",
        "in disk",
        "local disk",
        "file system",
        "filesystem",
        "salva nel workspace",
        "scrivi nel workspace",
        "su disco",
        "sul disco"
    };
    for (const auto& target : fs_targets) {
        if (lower.find(target) != std::string::npos) {
            return true;
        }
    }

    // 2. Explicit file creation / saving action phrases
    static const std::vector<std::string> file_action_phrases = {
        "create a file",
        "create file",
        "make a file",
        "make file",
        "new file",
        "save a file",
        "save file",
        "write a file",
        "write file",
        "save to file",
        "save into file",
        "save in file",
        "write to file",
        "write into file",
        "dump to file",
        "output to file",
        "export to file",
        "store in file",
        "save to a file",
        "write to a file",
        "save to path",
        "write to path",
        "save as ",
        "save it as ",
        "save this as ",
        "save it to ",
        "save this to ",
        "write it to ",
        "write this to ",
        "file named ",
        "file called ",
        "named file ",
        "called file ",
        "edit file",
        "modify file",
        "update file",
        "patch file",
        "replace in file",
        "crea un file",
        "crea file",
        "salva file",
        "salva su file",
        "salva in file",
        "scrivi su file",
        "salva come ",
        "salva in ",
        "salva su ",
        "file chiamato ",
        "file chiamata "
    };
    for (const auto& phrase : file_action_phrases) {
        if (lower.find(phrase) != std::string::npos) {
            return true;
        }
    }

    // 3. Named / called with filename or extension pattern
    auto check_named_target = [&](const std::string& prefix) -> bool {
        size_t pos = 0;
        while ((pos = lower.find(prefix, pos)) != std::string::npos) {
            size_t start = pos + prefix.size();
            while (start < lower.size() && (lower[start] == ' ' || lower[start] == '"' || lower[start] == '\'' || lower[start] == '`')) {
                start++;
            }
            size_t end = start;
            while (end < lower.size() && (std::isalnum((unsigned char)lower[end]) || lower[end] == '_' || lower[end] == '-' || lower[end] == '.' || lower[end] == '/' || lower[end] == '\\')) {
                end++;
            }
            if (end > start) {
                std::string target = lower.substr(start, end - start);
                // If target contains a dot with an extension (e.g. "calc.html", "main.py"), it's a file!
                if (target.find('.') != std::string::npos) {
                    return true;
                }
            }
            pos = end;
        }
        return false;
    };

    if (check_named_target("named ")) return true;
    if (check_named_target("called ")) return true;
    if (check_named_target("name it ")) return true;
    if (check_named_target("call it ")) return true;
    if (check_named_target("chiamato ")) return true;
    if (check_named_target("chiamata ")) return true;

    // 4. File path or filename with common extension in an action context
    static const std::vector<std::string> extensions = {
        ".html", ".htm", ".js", ".mjs", ".ts", ".jsx", ".tsx", ".css", ".scss",
        ".py", ".cpp", ".c", ".h", ".hpp", ".cu", ".cuh", ".cs", ".java", ".go",
        ".rs", ".php", ".rb", ".json", ".xml", ".yaml", ".yml", ".toml", ".ini",
        ".txt", ".md", ".csv", ".sql", ".sh", ".bat", ".ps1", ".gltf", ".glb",
        ".obj", ".stl", ".svg", ".log"
    };

    static const std::vector<std::string> action_verbs = {
        "create", "save", "write", "dump", "export", "generate", "make",
        "edit", "modify", "update", "patch", "overwrite", "into", "to", "in",
        "crea", "salva", "scrivi", "modifica", "aggiorna"
    };

    for (const auto& ext : extensions) {
        size_t ext_pos = 0;
        while ((ext_pos = lower.find(ext, ext_pos)) != std::string::npos) {
            size_t after_ext = ext_pos + ext.size();
            if (after_ext < lower.size() && std::isalnum((unsigned char)lower[after_ext])) {
                ext_pos = after_ext;
                continue;
            }

            size_t token_start = ext_pos;
            while (token_start > 0 && (std::isalnum((unsigned char)lower[token_start - 1]) ||
                   lower[token_start - 1] == '_' || lower[token_start - 1] == '-' ||
                   lower[token_start - 1] == '/' || lower[token_start - 1] == '\\' ||
                   lower[token_start - 1] == '.')) {
                token_start--;
            }

            std::string token = lower.substr(token_start, after_ext - token_start);

            // Filter out common false positives
            if (token == "node.js" || token == "vue.js" || token == "three.js" ||
                token == "react.js" || token == "next.js" || token == "d3.js") {
                ext_pos = after_ext;
                continue;
            }

            // Check if there is a file action verb in the nearby text (within ~40 chars preceding the filename)
            size_t window_start = (token_start > 40) ? (token_start - 40) : 0;
            std::string preceding_window = lower.substr(window_start, token_start - window_start);
            for (const auto& verb : action_verbs) {
                size_t vpos = preceding_window.find(verb);
                if (vpos != std::string::npos) {
                    bool left_boundary = (vpos == 0 || !std::isalnum((unsigned char)preceding_window[vpos - 1]));
                    bool right_boundary = (vpos + verb.size() == preceding_window.size() || !std::isalnum((unsigned char)preceding_window[vpos + verb.size()]));
                    if (left_boundary && right_boundary) {
                        return true;
                    }
                }
            }

            ext_pos = after_ext;
        }
    }

    return false;
}

bool is_security_audit_intent(const std::string& prompt) {
    if (prompt.empty()) return false;
    if (prompt.find("<security_audit_protocol>") != std::string::npos) return true;

    std::string lower;
    lower.reserve(prompt.size());
    for (char c : prompt) {
        lower.push_back((char)std::tolower((unsigned char)c));
    }

    static const std::vector<std::string> direct_audit_phrases = {
        "security assessment",
        "security audit",
        "security review",
        "security scan",
        "security analysis",
        "security evaluation",
        "vulnerability assessment",
        "vulnerability audit",
        "vulnerability scan",
        "vulnerability analysis",
        "find vulnerabilities",
        "find security",
        "check for vulnerabilities",
        "look for vulnerabilities",
        "search for vulnerabilities",
        "hunt for vulnerabilities",
        "code audit",
        "source code audit",
        "repo audit",
        "repository audit",
        "audit this project",
        "audit the project",
        "audit this repo",
        "audit the repo",
        "audit this codebase",
        "audit the codebase",
        "penetration test",
        "pentest",
        "leaked sensitive",
        "sensitive info",
        "sensitive data",
        "leaked secret",
        "leaked credential",
        "leaked key",
        "leaked token",
        "secret scan",
        "check for secrets",
        "check for leaks",
        "check for leaked",
        "exposed secrets",
        "exposed credentials",
        "opsec",
        "analisi di sicurezza",
        "audit di sicurezza",
        "valutazione di sicurezza",
        "revisione di sicurezza",
        "trova vulnerabilit",
        "cerca vulnerabilit",
        "controlla vulnerabilit",
        "informazioni sensibili",
        "dati sensibili",
        "segreti esposti",
        "credenziali esposte"
    };

    for (const auto& phrase : direct_audit_phrases) {
        if (lower.find(phrase) != std::string::npos) {
            return true;
        }
    }

    // Contextual combination: security/bug-hunting term + codebase/project/repository target
    const bool has_sec_term =
        lower.find("vulnerabilit") != std::string::npos ||
        lower.find("hardcoded secret") != std::string::npos ||
        lower.find("hardcoded password") != std::string::npos ||
        lower.find("hardcoded key") != std::string::npos ||
        lower.find("security bug") != std::string::npos ||
        lower.find("security issue") != std::string::npos ||
        lower.find("security flaw") != std::string::npos;

    const bool has_repo_target =
        lower.find("project") != std::string::npos ||
        lower.find("repo") != std::string::npos ||
        lower.find("codebase") != std::string::npos ||
        lower.find("workspace") != std::string::npos ||
        lower.find("github.com") != std::string::npos ||
        lower.find("gitlab.com") != std::string::npos ||
        lower.find("bitbucket.org") != std::string::npos ||
        lower.find("progetto") != std::string::npos ||
        lower.find("codice") != std::string::npos;

    const bool is_pure_definition_q =
        lower.rfind("what is ", 0) == 0 ||
        lower.rfind("what are ", 0) == 0 ||
        lower.rfind("explain ", 0) == 0 ||
        lower.rfind("cos'è ", 0) == 0 ||
        lower.rfind("cosa sono ", 0) == 0;

    if (has_sec_term && has_repo_target && !is_pure_definition_q) {
        return true;
    }

    return false;
}

const std::string& get_security_audit_protocol_prompt(bool compact) {
    static const std::string kCompactSecurityAuditProtocol = R"AUDIT(<security_audit_protocol>
Execute a deep, zero-false-positive codebase security & OPSEC audit before writing your report:
1. **Tool Discipline & `<round_digest>` Memory:** ALWAYS read files via `read_file` (batch 2–4 files per round; use `start_line`/`end_line` if truncated). NEVER use `cat`, `sed`, `awk`, `head`, or `tail` via `execute_command` to read files, and NEVER repeat an identical command/read. Work strictly in `.` (never `/tmp`). On every round after Round 1, right before `<tool_call>`, emit a compact `<round_digest>` (1–3 short bullets, <80 tokens) summarizing verified `File.ext#Lstart-Lend` facts from the previous tool output (e.g. whether a helper verifies JWT signatures vs. only extracts raw Bearer, 0-caller dead code, confirmed flaws, or ruled-out paths) so facts persist cleanly across context compaction.
2. **Phase 1 (Scope & Boundaries):** List source/config/deploy files, skim `SECURITY.md` in <=2 rounds to record trust boundaries & documented security promises, then move IMMEDIATELY to production code (`src/main/**` or equivalent).
3. **Phase 2 (Entrypoints & Helper Bodies):** Read EVERY gateway/controller/filter/handler AND trace security calls into helper/provider implementations:
   - Auth/OIDC/JWT: never assume `process*`/`extract*`/`parse*` verifies signatures or `exp`/`iss`/`aud`—read the helper body! Compare sibling gateways (REST, WS, SSE, gRPC, MCP, WebDAV, BFF) for bypassed auth gates.
   - Policy/OPA/OpenAPI: check whether raw unverified Base64 JWT payloads reach OPA, compare documented `input` schema vs actual Map/JSON built in code, and check `secured: false` + policy interactions.
   - Path/Proxy/TLS/SSRF/Helm: compare gate path (`getRequestPath()`) vs forwarded URI (`getRequestURI()`), `;` matrix params, `replaceFirst`, TLS hostname/SAN verification, dynamic SSL/client reload races, and Helm vs `config.yaml` defaults.
4. **Phase 3 (Git/OPSEC):** If checking leaks/OPSEC, inspect `git log -p --all` (excluding `demo*`) for scrubbed infra IDs (`vpce-*`, ARNs, internal hosts), hardcoded passwords/keys, vs `HEAD`.
5. **Phase 4 (MANDATORY PRE-REPORT CALLER-TRACE & VERBATIM RE-READ GATE):**
   - **Mandatory Caller-Trace Rule (`grep` before reporting any helper/service method):** Before reporting any bug in a utility or helper function/method (like `isSafeUri` or `PolicyService.evaluate`), run `grep -rn` across production source directories (`src/`, `web/`, `src/main/`, etc.) via `execute_command` to list every caller. If `0` production callers exist, DROP it as dead code (never invent headers like `X-Forwarded-Target`). If multiple callers exist, `read_file` EVERY production caller to check whether any caller passes unvalidated/unverified input!
   - **Mandatory Pre-Report Re-Read (Defeats Compaction Pseudo-Code):** Right before writing the final report (after compaction), call `read_file` one last time on the exact `start_line`..`end_line` of each surviving finding and copy-paste the code verbatim — NEVER reconstruct code blocks, method names (e.g. `initialize()`), or statements (e.g. `input.put("path", ...)`) from memory!
   - **Hostile Maintainer Filter:** Drop any finding disproved by caller hashing (`hashApiKey`) or safe library defaults (Nimbus clock skew, 128-bit `SecureRandom`).
6. **Phase 5 (Report):** During Phases 1–4, ALWAYS include `<tool_call>` in every response — NEVER output a standalone progress update without `<tool_call>` until your entire audit is complete. Write your final report directly in chat Markdown (NEVER invoke `write_file`/`edit_file` unless the user explicitly asked to save a file). Cite exact `path/to/File.ext#Lstart-Lend` and verbatim code quotes, ordered `Critical` -> `Low` with Summary Matrix and Minimal Remediation.
</security_audit_protocol>)AUDIT";

    static const std::string kSecurityAuditProtocol = R"AUDIT(<security_audit_protocol>
When asked to perform a security assessment, vulnerability audit, or sensitive-information / leak check on a codebase, execute ALL applicable phases below autonomously using your file and shell tools BEFORE writing your final report. Never guess what a helper method does from its name, and never stop after reading only a few files.

### Execution & Workspace Rules
- Work strictly inside the active workspace directory (`.` — NEVER clone or write into `/tmp`). If the target repository is given as a Git URL and not yet in `.`, clone it into `./<repo-name>` first.
- ALWAYS use `read_file` (batching 3–6 files per round, using `start_line`/`end_line` if truncated) to read source and documentation files. NEVER use `cat`, `sed`, `awk`, `head`, or `tail` via `execute_command` to read files, and NEVER repeat an identical command.
- Spend at most 1–2 rounds on `SECURITY.md` / docs, then move immediately into reading production source files (`src/main/**` or equivalent).
- Every `read_file` response begins with `File: <path> (Showing lines X-Y of TOTAL)` and `{line_no}: ` prefixes. Use ONLY those exact file paths and verified line numbers.
- During Phases 1–4, right before `<tool_call>` on each round after Round 1, emit a compact `<round_digest>...</round_digest>` block (1–3 short bullets, <90 tokens) recording verified `path/to/File.ext#Lstart-Lend` facts from the previous tool output (e.g., which helper verifies signatures vs. only strips `"Bearer "`, 0-caller dead code, confirmed vulnerabilities, or disproved hypotheses). ALWAYS attach `<tool_call>` in that same message — NEVER stop mid-audit with a text-only progress update before inspecting all entrypoints, callers, and verbatim snippets.

### Phase 1 — Scope, Trust Boundaries & Documented Guarantees
1. List all production source files, configuration files, deployment manifests (Docker, Helm, K8s, CI/CD workflows), and security/architecture docs (`SECURITY.md`, `README.md`, `docs/**`).
2. Read `SECURITY.md` and security/auth documentation FIRST. Record:
   - Which listeners/endpoints face untrusted networks vs. trusted internal networks.
   - What security invariants the documentation promises to operators (e.g., token validation rules, policy input schemas, path blocking, TLS verification, signing modes).

### Phase 2 — Full Entrypoint & Call-Graph Tracing (Read Actual Helper Implementations!)
Read EVERY network entrypoint / controller / gateway / filter / RPC handler and trace each security-critical call all the way into its underlying utility/provider implementation:
1. **Authentication & Token Verification:**
   - Do NOT assume a method named `processToken`, `extractToken`, `parseJwt`, or `getAuth` verifies cryptographic signatures or `exp`/`iss`/`aud`! Read the exact method body in the helper class.
   - Compare sibling entrypoints/gateways against each other: if Gateway A, B, and C use a centralized `AccessGate` / auth filter, check whether Gateway D or E (especially newly added AI/MCP, WebSocket, WebDAV, gRPC, BFF, or Token-Exchange endpoints) bypassed or partially re-implemented it.
   - For OAuth2 / OIDC / Federation / BFF services: trace signature verification, `alg` pinning, `iss`/`aud` validation, RFC 8693 token-exchange confused-deputy boundaries, `redirect_uri` / `state` / PKCE binding, cookie stripping before upstream proxying, and session/ticket lifecycle vs. token `exp`.
2. **Authorization & Policy Engines (OPA / RBAC / ABAC / OpenAPI):**
   - Verify that ONLY cryptographically verified claims reach the policy engine (check whether the policy evaluator re-decodes raw Base64 JWT payloads without verifying signatures).
   - Compare the documented policy input schema (`docs/*.md`) line-by-line against the actual JSON/Map constructed in code (check missing `method`/`path` fields or root-level claim flattening where user claims can overwrite request metadata).
   - Check fail-open vs. fail-closed behavior when `secured: false` is combined with a policy/OpenAPI spec, or when the policy engine is disabled/unreachable.
3. **Path, URL & Proxy Desynchronization:**
   - Compare the exact string representation inspected by security gates (e.g., percent-decoded `getRequestPath()`) against the string forwarded to backends (e.g., raw `getRequestURI()`).
   - Check URL matrix parameters (`;param`, `%3B`), dot-segments (`..`, `%2e%2e`), unanchored regex replacements (`replaceFirst` / `replaceAll` instead of literal prefix slicing), and secondary path headers (`Destination`, `X-Original-URL`, `X-Forwarded-*`).
4. **Outbound Connections, SSRF & TLS:**
   - Check every `SSLContext` / `SSLEngine` / `XnioSsl` / `HttpClient` / `TrustManager` instantiation: verify BOTH certificate-chain validation AND hostname/SAN verification (`ENDPOINT_IDENTIFICATION_ALGORITHM = "HTTPS"` or `X509ExtendedTrustManager`).
   - Check dynamic reload callbacks (truststore/keystore/JWKS rotation): verify whether rebuilding/shutting down a shared client leaves other components holding a closed or stale client.
   - Check SSRF guards for multi-A-record DNS (`getAllByName` vs `getByName`), redirects, and unbounded response body buffering.
5. **Packaging, Clustering & Deployment Defaults:**
   - Compare standalone `config.yaml` defaults against Helm charts (`values.yaml`, `templates/configmap.yaml`, `secret.yaml`, `service.yaml`, `NetworkPolicy`) to spot security flags silently dropped in Kubernetes templates.
   - Check distributed caches (Hazelcast/Redis) for raw credential storage, multicast defaults, and deserialization filters.

### Phase 3 — Full Git History & OPSEC Forensics (When Checking Leaks or Repo Exposure)
When checking for leaked secrets, internal infrastructure identifiers, or institutional fingerprints (or during a full repository audit):
1. Ensure full Git history is present (`git fetch --unshallow` if shallow; inspect `git tag`, `git branch -a`, and deleted files via `git log --all --diff-filter=D --summary`).
2. Exclude obvious local demo fixtures (`demo/`, `demo-e2e/`), and search the entire commit history (`git log -p --all`) across `src/**` and `config/**` for:
   - Real cloud infrastructure identifiers that were later scrubbed without rewriting history (AWS `vpce-*`, internal ARNs, internal hostnames/IPs, internal service names, internal tenant/trace prefixes).
   - Hardcoded keystore/truststore passwords, tokens, keys, `.jks`/`.p12`/`.pem` files, developer local paths, and uncleaned internal comments/acronyms in `HEAD`.
3. Clearly separate **(A) items exposed in Git commit history (scrubbed from `HEAD` but still in `.git`)**, **(B) operational fingerprints still in `HEAD`**, and **(C) verified clean checks** (what was checked and confirmed absent).

### Phase 4 — Mandatory "Hostile Maintainer" Self-Disproof & Pre-Report Verification Gate (ZERO FALSE POSITIVES)
Before including ANY vulnerability in your final report, execute ALL checks below using your tools:
1. **Mandatory Caller-Trace Rule (`grep` before reporting any helper/service method):** Before reporting any bug in a utility or helper function/method (like `isSafeUri` or `PolicyService.evaluate`), run `grep -rn` across production source directories (`src/`, `web/`, `src/main/`, etc.) via `execute_command` to list every caller. If `0` production callers exist, DROP it as dead code (never invent headers like `X-Forwarded-Target` or hypothetical callers). If multiple callers exist, call `read_file` on EVERY production caller to check whether any caller passes unvalidated or unverified input!
2. **Mandatory Pre-Report Re-Read (Defeats Compaction Pseudo-Code):** Right before writing the final report (after earlier tool outputs may have been compacted), call `read_file` one last time on the exact `start_line`..`end_line` of EACH surviving finding and copy-paste the code verbatim — NEVER reconstruct code blocks, method names (e.g., `initialize()`), or statements (e.g., `input.put("path", ...)`) from memory!
3. **Trace callers & callees for upstream sanitization:** Could the input already be SHA-256 hashed, normalized, or validated one layer up (e.g., API keys hashed via `hashApiKey` before map lookup)? If yes, DROP the finding.
4. **Check library defaults:** Does the underlying library already enforce a safe default (e.g., Nimbus `DefaultJWTClaimsVerifier` already enforcing 60s clock skew; `SecureRandom` 16 bytes = 128-bit entropy)? Do NOT pad the report with textbook filler ("use 256 bits instead of 128 bits", generic "add rate limiting", or theoretical timing attacks on hashed lookups).
5. **Verify exact file & line numbers:** Every finding MUST reference exact files (`path/to/File.ext#Lstart-Lend`) and verified line ranges from `read_file` output, and any quoted existing code MUST exist verbatim in that file.
6. **Respect `SECURITY.md` deployment boundaries:** Explicitly state applicability conditions (which config flag or listener must be enabled) and distinguish data-plane exposures from internal defense-in-depth / packaging gaps.

### Phase 5 — Report Structure
Write your complete report directly as chat Markdown (NEVER invoke `write_file` or `edit_file` or wrap the report inside `<tool_call>` unless the user explicitly asked to create/save a file). Present confirmed findings only, ordered by real-world impact (`Critical` -> `High` -> `Medium` -> `Low`):
- **Executive Summary & Summary Matrix** (`ID`, `Severity`, `Title`, `Applicability Condition`, `Primary Files`).
- **Detailed Technical Analysis per Finding:**
  - *Affected Locations* (exact file paths + `#Lstart-Lend` + method names)
  - *Technical Mechanics* (numbered step-by-step trace through actual verbatim code quotes)
  - *Minimal, Backward-Compatible Remediation*
- **Prioritized Remediation Plan** (Phase 1: zero-downtime perimeter/config checks; Phase 2: code patches; Phase 3: repo/governance hygiene).
</security_audit_protocol>)AUDIT";
    return compact ? kCompactSecurityAuditProtocol : kSecurityAuditProtocol;
}

void register_agentic_routes(httplib::Server& svr) {
    svr.Get("/proxy.pac", [](const httplib::Request& req, httplib::Response& res) {
        std::string host_header = req.get_header_value("Host");
        std::string proxy_host = "127.0.0.1";
        if (!host_header.empty()) {
            size_t colon = host_header.find(':');
            proxy_host = (colon != std::string::npos) ? host_header.substr(0, colon) : host_header;
        }
        int p_port = moecher::proxy::g_proxy_port.load();
        std::string pac = "function FindProxyForURL(url, host) {\n"
                          "  if (shExpMatch(host, \"localhost\") || shExpMatch(host, \"127.0.0.1\") || shExpMatch(host, \"" + proxy_host + "\") || isPlainHostName(host) || isInNet(host, \"10.0.0.0\", \"255.0.0.0\") || isInNet(host, \"192.168.0.0\", \"255.255.0.0\")) {\n"
                          "    return \"DIRECT\";\n"
                          "  }\n"
                          "  return \"PROXY " + proxy_host + ":" + std::to_string(p_port) + "; DIRECT\";\n"
                          "}\n";
        res.set_content(pac, "application/x-ns-proxy-autoconfig");
    });

    // One-Click Remote Client Windows Setup Batch File
    svr.Get("/api/proxy/setup.bat", [](const httplib::Request& req, httplib::Response& res) {
        std::string host_header = req.get_header_value("Host");
        std::string proxy_host = "127.0.0.1";
        if (!host_header.empty()) {
            size_t colon = host_header.find(':');
            proxy_host = (colon != std::string::npos) ? host_header.substr(0, colon) : host_header;
        }
        int p_port = moecher::proxy::g_proxy_port.load();
        std::string bat = "@echo off\r\n"
                          "setlocal\r\n"
                          "chcp 65001 >nul\r\n"
                          "echo ===============================================================================\r\n"
                          "echo   Configuring Windows Client Proxy to route through MinnieTheMoEcher\r\n"
                          "echo   Proxy Server: " + proxy_host + ":" + std::to_string(p_port) + "\r\n"
                          "echo ===============================================================================\r\n"
                          "reg add \"HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Internet Settings\" /v ProxyEnable /t REG_DWORD /d 1 /f >nul\r\n"
                          "reg add \"HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Internet Settings\" /v ProxyServer /t REG_SZ /d \"http=" + proxy_host + ":" + std::to_string(p_port) + ";https=" + proxy_host + ":" + std::to_string(p_port) + "\" /f >nul\r\n"
                          "reg add \"HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Internet Settings\" /v ProxyOverride /t REG_SZ /d \"<local>;localhost;127.0.0.1;" + proxy_host + "\" /f >nul\r\n"
                          "echo.\r\n"
                          "echo [SUCCESS] Windows System & Browser Proxy configured to " + proxy_host + ":" + std::to_string(p_port) + "!\r\n"
                          "echo Edge, Chrome, and system web browsers will now route external traffic transparently.\r\n"
                          "echo.\r\n"
                          "echo To disable later, run restore_proxy.bat or disable Proxy in Windows Settings.\r\n"
                          "echo.\r\n"
                          "pause\r\n";
        res.set_header("Content-Disposition", "attachment; filename=\"setup_proxy.bat\"");
        res.set_content(bat, "application/x-bat");
    });

    // One-Click Remote Client Windows Restore / Disable Batch File
    svr.Get("/api/proxy/restore.bat", [](const httplib::Request&, httplib::Response& res) {
        std::string bat = "@echo off\r\n"
                          "setlocal\r\n"
                          "chcp 65001 >nul\r\n"
                          "echo ===============================================================================\r\n"
                          "echo   Disabling Windows Client Proxy\r\n"
                          "echo ===============================================================================\r\n"
                          "reg add \"HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Internet Settings\" /v ProxyEnable /t REG_DWORD /d 0 /f >nul\r\n"
                          "echo.\r\n"
                          "echo [SUCCESS] Windows System Proxy has been disabled.\r\n"
                          "echo.\r\n"
                          "pause\r\n";
        res.set_header("Content-Disposition", "attachment; filename=\"restore_proxy.bat\"");
        res.set_content(bat, "application/x-bat");
    });

    // Proxy Status API
    svr.Get("/api/proxy/status", [](const httplib::Request& req, httplib::Response& res) {
        std::string host_header = req.get_header_value("Host");
        std::string proxy_host = "127.0.0.1";
        if (!host_header.empty()) {
            size_t colon = host_header.find(':');
            proxy_host = (colon != std::string::npos) ? host_header.substr(0, colon) : host_header;
        }
        int p_port = moecher::proxy::g_proxy_port.load();
        bool is_running = moecher::proxy::g_proxy_running.load();
        json status = {
            {"status", is_running ? "active" : "disabled"},
            {"proxy_running", is_running},
            {"proxy_port", p_port},
            {"detected_host", proxy_host},
            {"proxy_host", proxy_host},
            {"remote_addr", req.remote_addr},
            {"pac_url", "http://" + host_header + "/proxy.pac"},
            {"setup_bat_url", "http://" + host_header + "/api/proxy/setup.bat"}
        };
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.set_content(status.dump(), "application/json");
    });

    svr.Post("/api/tool/execute", [](const httplib::Request& req, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");

        json req_data;
        try { req_data = json::parse(req.body); }
        catch (...) {
            res.status = 400;
            res.set_content("{\"error\":\"Invalid JSON\"}", "application/json");
            return;
        }

        std::string tool_name = req_data.value("name", req_data.value("tool", ""));
        json args = json::object();
        if (req_data.contains("arguments")) {
            if (req_data["arguments"].is_string()) {
                try { args = json::parse(req_data["arguments"].get<std::string>()); }
                catch (...) {}
            } else if (req_data["arguments"].is_object()) {
                args = req_data["arguments"];
            }
        }

        int timeout_ms = moecher::tooling::json_get_int(req_data, "timeout_ms", 60000);
        // Security (FINDING-002): Ignore client-supplied workspace_boundary_enforced & authorized_paths
        auto is_path_authorized = [&](const std::string& p) -> bool {
            return moecher::tooling::is_server_authorized_file_path(p);
        };

        json resp_data = json::object();
        std::string output;

        try {

        if (!g_enable_tools) {
            resp_data["success"] = false;
            resp_data["output"] = "Error: Tool execution is disabled on this server.";
            res.set_content(resp_data.dump(), "application/json");
            return;
        }

        if (tool_name.rfind("mcp__", 0) != 0 && tool_name.rfind("tinobruno-", 0) != 0 &&
            tool_name != "record_finding" && tool_name != "record_ruled_out" &&
            tool_name != "queue_oauth_action" && tool_name != "browser_action" &&
            tool_name != "search_past_chats" && tool_name != "invoke_agent" &&
            tool_name != "send_notification") {
            bool is_active = false;
            for (const auto& t : g_current_active_tools) {
                if (t.contains("function") && t["function"].value("name", "") == tool_name) {
                    is_active = true;
                    break;
                }
            }
            if (!is_active) {
                resp_data["success"] = false;
                resp_data["output"] = "Error: Tool '" + tool_name + "' is disabled in current settings.";
                res.set_content(resp_data.dump(), "application/json");
                return;
            }
        }

        if (tool_name == "record_finding") {
            std::string sid = req_data.value("session_id", "");
            std::string slice = req_data.value("slice", "");
            output = moecher::audit::record_finding_tool(args, sid, slice);
        } else if (tool_name == "record_ruled_out") {
            std::string sid = req_data.value("session_id", "");
            output = moecher::audit::record_ruled_out_tool(args, sid);
        } else if (tool_name == "read_file") {
            std::string path = moecher::tooling::json_get_string(args, "path", "");
            int start_line = moecher::tooling::json_get_int(args, "start_line", 1);
            int end_line = moecher::tooling::json_get_int(args, "end_line", -1);
            size_t req_max_bytes = (size_t)std::clamp(moecher::tooling::json_get_int(args, "max_bytes", 64000), 4000, 65536);
            if (!path.empty() && !moecher::audit::get_active_audit_session_id().empty()) {
                std::string active_repo = moecher::audit::get_active_audit_repo_abs();
                if (!active_repo.empty() && is_path_authorized(active_repo)) {
                    namespace fs = std::filesystem;
                    std::error_code rp_ec;
                    fs::path req_p(path);
                    if (req_p.is_relative()) {
                        fs::path direct_cand = fs::path(active_repo) / req_p;
                        if (fs::exists(direct_cand, rp_ec) && fs::is_regular_file(direct_cand, rp_ec)) {
                            path = direct_cand.generic_string();
                        } else if (req_p == req_p.filename() && !req_p.filename().empty()) {
                            std::string fname = req_p.filename().string();
                            fs::path found_in_active;
                            int match_cnt = 0;
                            fs::recursive_directory_iterator rit(fs::path(active_repo), fs::directory_options::skip_permission_denied, rp_ec), rend;
                            for (; rit != rend; rit.increment(rp_ec)) {
                                if (rp_ec) { rp_ec.clear(); continue; }
                                if (rit.depth() > 10) { rit.disable_recursion_pending(); continue; }
                                std::string dn = rit->path().filename().string();
                                if (rit->is_directory(rp_ec)) {
                                    if (dn == ".git" || dn == "node_modules" || dn == "target" || dn == "build") rit.disable_recursion_pending();
                                    continue;
                                }
                                if (dn == fname) {
                                    found_in_active = rit->path();
                                    if (++match_cnt > 1) break;
                                }
                            }
                            if (match_cnt == 1) {
                                path = found_in_active.generic_string();
                            }
                        }
                    }
                }
            }
            if (!is_path_authorized(path)) {
                resp_data["authorization_required"] = {
                    {"tool", "read_file"},
                    {"path", path}
                };
                output = "[Authorization Required: The path '" + path + "' is outside the workspace directory (" + moecher::tooling::get_workspace_directory() + "). Action requires explicit user authorization.]";
            } else {
                output = moecher::tooling::read_file(path, start_line, end_line, req_max_bytes, "*");
            }
        } else if (tool_name == "list_directory") {
            std::string path = moecher::tooling::json_get_string(args, "path", ".");
            if (path.empty()) path = ".";
            bool recursive = moecher::tooling::json_get_bool(args, "recursive", false);
            int max_entries = moecher::tooling::json_get_int(args, "max_entries", 200);
            if (!is_path_authorized(path)) {
                resp_data["authorization_required"] = {
                    {"tool", "list_directory"},
                    {"path", path}
                };
                output = "[Authorization Required: The path '" + path + "' is outside the workspace directory (" + moecher::tooling::get_workspace_directory() + "). Action requires explicit user authorization.]";
            } else {
                output = moecher::tooling::list_directory(path, recursive, max_entries, "*");
            }
        } else if (tool_name == "search_files") {
            std::string pattern = moecher::tooling::json_get_string(args, "pattern", moecher::tooling::json_get_string(args, "query", ""));
            std::string path = moecher::tooling::json_get_string(args, "path", ".");
            if (path.empty()) path = ".";
            bool is_regex = moecher::tooling::json_get_bool(args, "is_regex", true);
            bool case_sensitive = moecher::tooling::json_get_bool(args, "case_sensitive", true);
            int context_lines = moecher::tooling::json_get_int(args, "context_lines", 0);
            int max_results = moecher::tooling::json_get_int(args, "max_results", 80);
            if (!is_path_authorized(path)) {
                resp_data["authorization_required"] = {
                    {"tool", "search_files"},
                    {"path", path}
                };
                output = "[Authorization Required: The path '" + path + "' is outside the workspace directory (" + moecher::tooling::get_workspace_directory() + "). Action requires explicit user authorization.]";
            } else {
                output = moecher::tooling::search_files(pattern, path, is_regex, case_sensitive, context_lines, max_results, "*");
            }
        } else if (tool_name == "write_file") {
            std::string path = moecher::tooling::json_get_string(args, "path", "");
            std::string content = moecher::tooling::json_get_string(args, "content", "");
            bool overwrite = moecher::tooling::json_get_bool(args, "overwrite", true);
            bool allow_shrink = moecher::tooling::json_get_bool(args, "allow_shrink", false);
            if (moecher::tooling::json_get_bool(args, "__truncated", false)) {
                output = "[Error: write_file tool call was cut off mid-stream before closing </tool_call>. Disk file was NOT modified to prevent corruption. Use edit_file for targeted updates.]";
            } else if (!is_path_authorized(path)) {
                resp_data["authorization_required"] = {
                    {"tool", "write_file"},
                    {"path", path}
                };
                output = "[Authorization Required: The path '" + path + "' is outside the workspace directory (" + moecher::tooling::get_workspace_directory() + "). Action requires explicit user authorization.]";
            } else {
                output = moecher::tooling::write_file(path, content, overwrite, "*", allow_shrink);
            }
        } else if (tool_name == "edit_file") {
            std::string path = moecher::tooling::json_get_string(args, "path", "");
            std::string target_content = moecher::tooling::json_get_string(args, "target_content", "");
            std::string replacement_content = moecher::tooling::json_get_string(args, "replacement_content", "");
            if (moecher::tooling::json_get_bool(args, "__truncated", false)) {
                output = "[Error: edit_file tool call was cut off mid-stream before closing </tool_call> because output hit max_tokens / context limit. Disk file was NOT modified. Keep <think> concise (<1,500 tokens) and apply smaller targeted edit_file patches.]";
            } else if (!is_path_authorized(path)) {
                resp_data["authorization_required"] = {
                    {"tool", "edit_file"},
                    {"path", path}
                };
                output = "[Authorization Required: The path '" + path + "' is outside the workspace directory (" + moecher::tooling::get_workspace_directory() + "). Action requires explicit user authorization.]";
            } else {
                output = moecher::tooling::edit_file(path, target_content, replacement_content, "*");
            }
        } else if (tool_name == "execute_command") {
            std::string cmd = moecher::tooling::json_get_string(args, "command", "");
            output = moecher::tooling::execute_system_command(cmd, timeout_ms, 32768, /*use_workspace_cwd=*/true);
        } else if (tool_name == "minnie_express") {
            std::string expr = moecher::tooling::json_get_string(args, "expression", moecher::tooling::json_get_string(args, "emotion", "wink"));
            int dur = moecher::tooling::json_get_int(args, "duration_sec", 6);
            resp_data["minnie_expression"] = {{"expression", expr}, {"duration_sec", dur}};
            output = "Minnie avatar is now expressing '" + expr + "' in the Web UI.";
        } else if (tool_name == "youtube_search") {
            std::string query = args.value("query", "");
            int num_results = args.value("num_results", 3);
            auto doc = moecher::tooling::search_youtube_direct(query, num_results);
            if (doc.clean_text.empty()) {
                // Fall back to configured search engine if direct YouTube gave 0 results
                std::string api_key = args.value("api_key", "");
                if (api_key.empty() && args.contains("tavily_api_key")) {
                    api_key = args.value("tavily_api_key", "");
                }
                std::string provider = args.value("provider", "");
                doc = moecher::tooling::web_search_full(query, num_results, "", provider, api_key);
            }
            output = doc.clean_text;
            resp_data["retrieved_document"] = {
                {"url", doc.url},
                {"title", doc.title.empty() ? ("YouTube: " + query) : doc.title},
                {"html", doc.raw_html},
                {"snippet", (doc.clean_text.size() > 300 ? doc.clean_text.substr(0, 300) + "..." : doc.clean_text)}
            };
        } else if (tool_name == "web_search" || tool_name == "google_search") {
            std::string query = args.value("query", "");
            int num_results = args.value("num_results", 5);
            std::string site = args.value("site", "");
            std::string provider = args.value("provider", "");
            std::string api_key = args.value("api_key", "");
            if (api_key.empty() && args.contains("tavily_api_key")) {
                api_key = args.value("tavily_api_key", "");
            }
            std::string cx = args.value("cx", "");
            if (cx.empty() && args.contains("google_search_cx")) {
                cx = args.value("google_search_cx", "");
            }
            std::string searx_url = args.value("searxng_url", "");
            auto doc = moecher::tooling::web_search_full(query, num_results, site, provider, api_key, cx, searx_url);
            output = doc.clean_text;
            resp_data["retrieved_document"] = {
                {"url", doc.url},
                {"title", doc.title.empty() ? ("Web Search: " + query) : doc.title},
                {"html", doc.raw_html},
                {"snippet", (doc.clean_text.size() > 300 ? doc.clean_text.substr(0, 300) + "..." : doc.clean_text)}
            };
        } else if (tool_name == "fetch_url") {
            std::string url = args.value("url", "");
            std::string mode = args.value("mode", "text");
            std::string pattern = args.value("pattern", "");
            int offset = args.value("offset", 0);
            int max_chars = args.value("max_chars", 4000);
            auto doc = moecher::tooling::fetch_url_full(url, std::min(timeout_ms, 30000), max_chars, mode, pattern, offset);
            output = doc.clean_text;
            resp_data["retrieved_document"] = {
                {"url", doc.url},
                {"title", doc.title.empty() ? doc.url : doc.title},
                {"html", doc.raw_html},
                {"snippet", (doc.clean_text.size() > 300 ? doc.clean_text.substr(0, 300) + "..." : doc.clean_text)}
            };
        } else if (tool_name == "queue_oauth_action") {
            resp_data["success"] = true;
            output = moecher::platform::enqueue_outbound_oauth_action(args, "", "", "Interactive Chat Agent");
            if (output.rfind("[Error", 0) == 0) resp_data["success"] = false;
        } else if (tool_name == "browser_action") {
            output = moecher::p5::execute_browser_action_tool(args, "", "", "Interactive Chat Agent");
            if (output.rfind("Error:", 0) == 0) resp_data["success"] = false;
        } else if (tool_name == "search_past_chats") {
            output = moecher::p5::execute_search_past_chats_tool(args, req_data.value("session_id", ""));
        } else if (tool_name == "invoke_agent") {
            output = moecher::p5::execute_invoke_agent_tool_http(args);
            if (output.rfind("Error:", 0) == 0) resp_data["success"] = false;
        } else if (tool_name == "send_notification") {
            output = moecher::p5::execute_send_notification_tool(args);
        } else if (moecher::mcp::MCPManager::instance().has_tool(tool_name)) {
            output = moecher::mcp::MCPManager::instance().call_tool(tool_name, args, timeout_ms);
        } else {
            output = "[Unknown tool: " + tool_name + "]";
        }

        } catch (const std::exception& ex) {
            resp_data["success"] = false;
            output = std::string("[Error executing tool '") + tool_name + "': " + ex.what() + "]";
        } catch (...) {
            resp_data["success"] = false;
            output = std::string("[Error executing tool '") + tool_name + "': unknown exception]";
        }

        resp_data["output"] = output;
        res.set_content(resp_data.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });
    svr.Options("/api/tool/execute", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.status = 204;
    });

    svr.Post("/api/audit/verify", [](const httplib::Request& req, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");

        json body;
        try {
            body = json::parse(req.body);
        } catch (...) {
            res.status = 400;
            res.set_content("{\"ok\":false,\"error\":\"Invalid JSON\"}", "application/json");
            return;
        }

        std::string markdown = body.value("markdown", "");
        std::vector<std::string> authorized_paths;
        if (body.contains("authorized_paths") && body["authorized_paths"].is_array()) {
            for (const auto& ap : body["authorized_paths"]) {
                if (ap.is_string()) authorized_paths.push_back(ap.get<std::string>());
            }
        }

        auto vres = moecher::tooling::verify_audit_citations(markdown, authorized_paths);
        LOG_INFO("[Audit Verifier] Checked %d citation(s), %d code quote(s) -> ok=%s, errors=%zu, skipped_no_repo=%s",
                 vres.checked_citations, vres.checked_snippets,
                 vres.ok ? "true" : "false", vres.errors.size(),
                 vres.skipped_no_local_repo ? "true" : "false");

        json resp = {
            {"ok", vres.ok},
            {"skipped_no_local_repo", vres.skipped_no_local_repo},
            {"checked_citations", vres.checked_citations},
            {"checked_snippets", vres.checked_snippets},
            {"errors", vres.errors}
        };
        res.set_content(resp.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });
    svr.Options("/api/audit/verify", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.status = 204;
    });

    // ── Persistent On-Disk Conversation & Agentic Checkpoint Store (sessions/<id>.json) ──
    static std::mutex s_sessions_mutex;
    auto get_sessions_dir = []() -> std::filesystem::path {
        std::error_code ec;
        std::filesystem::path p("sessions");
        if (!std::filesystem::exists(p, ec)) {
            std::filesystem::create_directories(p, ec);
        }
        return p;
    };

    svr.Get("/api/sessions", [get_sessions_dir](const httplib::Request&, httplib::Response& res) {
        std::lock_guard<std::mutex> lock(s_sessions_mutex);
        std::filesystem::path dir = get_sessions_dir();
        std::error_code ec;
        struct SessionMetaItem {
            int64_t updated_at = 0;
            json meta;
        };
        std::vector<SessionMetaItem> items;
        if (std::filesystem::exists(dir, ec)) {
            for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
                if (!entry.is_regular_file(ec)) continue;
                auto p = entry.path();
                if (p.extension() != ".json") continue;
                std::ifstream in(p, std::ios::binary);
                if (!in.is_open()) continue;
                try {
                    json doc = json::parse(in, nullptr, true, true);
                    if (!doc.is_object()) continue;
                    std::string id = doc.value("id", p.stem().string());
                    int64_t updated_at = doc.value("updated_at", (int64_t)0);
                    int64_t created_at = doc.value("created_at", updated_at);
                    std::string status = doc.value("status", "completed");
                    json meta = {
                        {"id", id},
                        {"title", doc.value("title", "Untitled Session")},
                        {"status", status},
                        {"model", doc.value("model", "")},
                        {"created_at", created_at},
                        {"updated_at", updated_at},
                        {"round", doc.value("round", 0)},
                        {"max_rounds", doc.value("max_rounds", 0)},
                        {"tool_calls_count", doc.value("tool_calls_count", 0)},
                        {"files_inspected_count", doc.value("files_inspected_count", 0)},
                        {"fact_ledger_count", doc.contains("fact_ledger") && doc["fact_ledger"].is_array() ? (int)doc["fact_ledger"].size() : 0},
                        {"is_security_audit", doc.value("is_security_audit", false)},
                        {"can_resume", doc.value("can_resume", status == "in_progress" || status == "interrupted")}
                    };
                    items.push_back({updated_at, std::move(meta)});
                } catch (...) {}
            }
        }
        std::sort(items.begin(), items.end(), [](const SessionMetaItem& a, const SessionMetaItem& b) {
            return a.updated_at > b.updated_at;
        });
        json arr = json::array();
        for (auto& it : items) arr.push_back(std::move(it.meta));
        json resp = {{"ok", true}, {"sessions", std::move(arr)}};
        res.set_content(resp.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Options("/api/sessions", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.status = 204;
    });

    svr.Get(R"(/api/sessions/([A-Za-z0-9_-]{1,80}))", [get_sessions_dir](const httplib::Request& req, httplib::Response& res) {
        std::string sid = req.matches[1].str();
        std::lock_guard<std::mutex> lock(s_sessions_mutex);
        std::filesystem::path file_path = get_sessions_dir() / (sid + ".json");
        std::error_code ec;
        if (!std::filesystem::exists(file_path, ec)) {
            res.status = 404;
            res.set_content("{\"ok\":false,\"error\":\"Session not found\"}", "application/json");
            return;
        }
        std::ifstream in(file_path, std::ios::binary);
        if (!in.is_open()) {
            res.status = 500;
            res.set_content("{\"ok\":false,\"error\":\"Unable to open session file\"}", "application/json");
            return;
        }
        std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        res.set_content(content, "application/json");
    });

    svr.Post(R"(/api/sessions/([A-Za-z0-9_-]{1,80}))", [get_sessions_dir](const httplib::Request& req, httplib::Response& res) {
        std::string sid = req.matches[1].str();
        json doc;
        try {
            doc = json::parse(req.body);
            if (!doc.is_object()) throw std::runtime_error("Expected JSON object");
        } catch (...) {
            res.status = 400;
            res.set_content("{\"ok\":false,\"error\":\"Invalid session JSON\"}", "application/json");
            return;
        }
        doc["id"] = sid;
        int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        if (!doc.contains("created_at") || !doc["created_at"].is_number_integer()) {
            doc["created_at"] = now_ms;
        }
        doc["updated_at"] = now_ms;

        std::string serialized = doc.dump(-1, ' ', false, json::error_handler_t::replace);
        std::lock_guard<std::mutex> lock(s_sessions_mutex);
        std::filesystem::path dir = get_sessions_dir();
        std::filesystem::path tmp_path = dir / (sid + ".json.tmp");
        std::filesystem::path dst_path = dir / (sid + ".json");
        {
            std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
            if (!out.is_open()) {
                res.status = 500;
                res.set_content("{\"ok\":false,\"error\":\"Failed to write session checkpoint\"}", "application/json");
                return;
            }
            out.write(serialized.data(), (std::streamsize)serialized.size());
            out.flush();
        }
        std::error_code ec;
        std::filesystem::rename(tmp_path, dst_path, ec);
        if (ec) {
            std::filesystem::copy_file(tmp_path, dst_path, std::filesystem::copy_options::overwrite_existing, ec);
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
        }
        json resp = {{"ok", true}, {"id", sid}, {"updated_at", now_ms}};
        res.set_content(resp.dump(), "application/json");
    });

    svr.Delete(R"(/api/sessions/([A-Za-z0-9_-]{1,80}))", [get_sessions_dir](const httplib::Request& req, httplib::Response& res) {
        std::string sid = req.matches[1].str();
        std::lock_guard<std::mutex> lock(s_sessions_mutex);
        std::filesystem::path file_path = get_sessions_dir() / (sid + ".json");
        std::error_code ec;
        bool existed = std::filesystem::remove(file_path, ec);
        json resp = {{"ok", true}, {"deleted", existed}};
        res.set_content(resp.dump(), "application/json");
    });

    svr.Options(R"(/api/sessions/([A-Za-z0-9_-]{1,80}))", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.status = 204;
    });

    svr.Get("/api/settings/search_provider", [](const httplib::Request&, httplib::Response& res) {
        auto search_settings = moecher::tooling::get_search_settings();
        res.set_content(search_settings.dump(), "application/json");
    });

    svr.Post("/api/settings/search_provider", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            std::string provider = body.value("provider", "tavily");
            std::string tavily_key = body.value("tavily_api_key", "");
            std::string brave_key = body.value("brave_api_key", "");
            std::string serper_key = body.value("serper_api_key", "");
            std::string searx_url = body.value("searxng_url", "https://searx.be");
            std::string google_key = body.value("google_search_api_key", "");
            std::string google_cx = body.value("google_search_cx", "");
            int fast_media = -1;
            if (body.contains("fast_media_search") && body["fast_media_search"].is_boolean()) {
                fast_media = body["fast_media_search"].get<bool>() ? 1 : 0;
            }

            moecher::tooling::set_search_settings(provider, tavily_key, brave_key, serper_key, searx_url, google_key, google_cx, fast_media);
            auto updated_settings = moecher::tooling::get_search_settings();
            res.set_content(updated_settings.dump(), "application/json");
        } catch (const std::exception& e) {
            json err = {{"status", "error"}, {"message", e.what()}};
            res.status = 400;
            res.set_content(err.dump(), "application/json");
        }
    });

    svr.Options("/api/settings/search_provider", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.status = 204;
    });

    // ── Hybrid External LLM Provider Settings (Google Gemini, Claude, OpenAI) ───
    svr.Get("/api/settings/llm_providers", [](const httplib::Request&, httplib::Response& res) {
        auto llm_settings = moecher::tooling::get_llm_provider_settings();
        res.set_content(llm_settings.dump(), "application/json");
    });

    svr.Post("/api/settings/llm_providers", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            moecher::tooling::set_llm_provider_settings(body);
            auto updated = moecher::tooling::get_llm_provider_settings();
            updated["status"] = "ok";
            res.set_content(updated.dump(), "application/json");
        } catch (const std::exception& e) {
            json err = {{"status", "error"}, {"message", e.what()}};
            res.status = 400;
            res.set_content(err.dump(), "application/json");
        }
    });

    svr.Options("/api/settings/llm_providers", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.status = 204;
    });

    svr.Post("/api/settings/llm_providers/test", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            moecher::tooling::set_llm_provider_settings(body);
            auto cur = moecher::tooling::get_llm_provider_settings();
            std::string prov = body.value("provider", cur.value("llm_provider", "google"));
            if (prov == "local") prov = "google";
            std::string mod = body.value("model", "");
            if (mod.empty()) {
                if (prov == "google" || prov == "gemini") mod = cur.value("gemini_model", "gemini-2.5-flash");
                else if (prov == "claude" || prov == "anthropic") mod = cur.value("claude_model", "claude-sonnet-4-20250514");
                else if (prov == "openai") mod = cur.value("openai_model", "gpt-4o");
            }
            json test_res = moecher::tooling::test_external_llm_provider(prov, mod);
            res.set_content(test_res.dump(), "application/json");
        } catch (const std::exception& e) {
            json err = {{"ok", false}, {"error", e.what()}};
            res.status = 400;
            res.set_content(err.dump(), "application/json");
        }
    });

    svr.Options("/api/settings/llm_providers/test", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.status = 204;
    });

    // ── Sandboxed @google/gemini-cli OAuth Bridge Endpoints ────────────────────
    svr.Get("/api/settings/gemini_cli/status", [](const httplib::Request&, httplib::Response& res) {
        json st = moecher::tooling::get_gemini_cli_status_json();
        res.set_content(st.dump(), "application/json");
    });

    svr.Post("/api/settings/gemini_cli/setup", [](const httplib::Request&, httplib::Response& res) {
        std::string err;
        bool ok = moecher::tooling::bootstrap_gemini_cli_runtime(&err);
        json st = moecher::tooling::get_gemini_cli_status_json();
        st["ok"] = ok;
        if (!err.empty()) st["error"] = err;
        res.set_content(st.dump(), "application/json");
    });

    svr.Post("/api/settings/gemini_cli/login", [](const httplib::Request&, httplib::Response& res) {
        std::string auth_url, err;
        bool ok = moecher::tooling::start_gemini_cli_oauth_login(&auth_url, &err);
        json st = moecher::tooling::get_gemini_cli_status_json();
        st["ok"] = ok;
        st["auth_url"] = auth_url;
        if (!err.empty()) st["error"] = err;
        res.set_content(st.dump(), "application/json");
    });

    svr.Post("/api/settings/gemini_cli/logout", [](const httplib::Request&, httplib::Response& res) {
        moecher::tooling::logout_gemini_cli_oauth();
        json st = moecher::tooling::get_gemini_cli_status_json();
        st["ok"] = true;
        res.set_content(st.dump(), "application/json");
    });

    svr.Options(R"(/api/settings/gemini_cli/.*)", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.status = 204;
    });

    svr.Get("/api/settings/google_search", [](const httplib::Request&, httplib::Response& res) {
        auto creds = moecher::tooling::get_google_search_credentials();
        bool configured = !creds.first.empty() && !creds.second.empty();
        std::string masked_key = "";
        if (!creds.first.empty()) {
            if (creds.first.size() > 8) {
                masked_key = creds.first.substr(0, 6) + "..." + creds.first.substr(creds.first.size() - 4);
            } else {
                masked_key = "********";
            }
        }
        json body = {
            {"configured", configured},
            {"api_key_set", !creds.first.empty()},
            {"cx_set", !creds.second.empty()},
            {"masked_api_key", masked_key},
            {"cx", creds.second}
        };
        res.set_content(body.dump(), "application/json");
    });

    svr.Post("/api/settings/google_search", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            std::string key = body.value("api_key", "");
            std::string cx = body.value("cx", "");
            moecher::tooling::set_google_search_credentials(key, cx);
            auto creds = moecher::tooling::get_google_search_credentials();
            json resp_body = {
                {"status", "ok"},
                {"configured", !creds.first.empty() && !creds.second.empty()},
                {"cx", creds.second}
            };
            res.set_content(resp_body.dump(), "application/json");
        } catch (const std::exception& e) {
            json err = {{"status", "error"}, {"message", e.what()}};
            res.status = 400;
            res.set_content(err.dump(), "application/json");
        }
    });

    svr.Get("/v1/workspace", [](const httplib::Request&, httplib::Response& res) {
        json info = {
            {"workspace_directory", moecher::tooling::get_workspace_directory()},
            {"default_timeout_sec", 60}
        };
        res.set_content(info.dump(), "application/json");
    });

    // ── MCP (Model Context Protocol) API Endpoints ──────────────────────────────
    svr.Get("/v1/mcp/servers", [](const httplib::Request&, httplib::Response& res) {
        json servers = moecher::mcp::MCPManager::instance().get_servers_status_json();
        json body = {
            {"object", "list"},
            {"data", servers}
        };
        res.set_content(body.dump(), "application/json");
    });
    svr.Options("/v1/mcp/servers", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.status = 204;
    });

    svr.Get("/v1/mcp/registry/search", [](const httplib::Request& req, httplib::Response& res) {
        std::string query = req.get_param_value("q");
        if (query.empty()) {
            query = req.get_param_value("search");
        }

        // If user pasted a URL like https://registry.modelcontextprotocol.io/?q=teams
        if (query.find("?q=") != std::string::npos) {
            size_t qpos = query.find("?q=");
            query = query.substr(qpos + 3);
            size_t amp = query.find('&');
            if (amp != std::string::npos) query = query.substr(0, amp);
        } else if (query.find("&q=") != std::string::npos) {
            size_t qpos = query.find("&q=");
            query = query.substr(qpos + 3);
            size_t amp = query.find('&');
            if (amp != std::string::npos) query = query.substr(0, amp);
        }

        std::string target_url;
        if (!query.empty()) {
            std::string encoded_q;
            for (char c : query) {
                if (isalnum((unsigned char)c) || c == '-' || c == '_' || c == '.' || c == '~') {
                    encoded_q += c;
                } else if (c == ' ') {
                    encoded_q += "%20";
                } else {
                    char hex[4];
                    snprintf(hex, sizeof(hex), "%%%02X", (unsigned char)c);
                    encoded_q += hex;
                }
            }
            target_url = "https://registry.modelcontextprotocol.io/v0.1/servers?search=" + encoded_q + "&version=latest";
        } else {
            target_url = "https://registry.modelcontextprotocol.io/v0.1/servers?limit=30&version=latest";
        }

        std::string cmd = "curl -s -m 15 -H " + moecher::mcp::escape_shell_arg("Accept: application/json") + " " + moecher::mcp::escape_shell_arg(target_url);
        std::string output = moecher::mcp::execute_curl_command(cmd, 15000);

        if (output.empty()) {
            res.status = 502;
            res.set_content("{\"servers\":[],\"error\":\"Failed to reach registry.modelcontextprotocol.io\"}", "application/json");
            return;
        }

        try {
            auto parsed = json::parse(output);
            res.set_content(parsed.dump(), "application/json");
        } catch (...) {
            res.status = 502;
            res.set_content("{\"servers\":[],\"error\":\"Invalid JSON returned from registry\"}", "application/json");
        }
    });

    svr.Options("/v1/mcp/registry/search", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "GET, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.status = 204;
    });

    // Server-Owned External Workspace Path Authorization Registry (FINDING-002)
    svr.Get("/api/workspace/authorize", [](const httplib::Request&, httplib::Response& res) {
        json resp = {
            {"status", "ok"},
            {"workspace_dir", moecher::tooling::get_workspace_directory()},
            {"authorized_paths", moecher::tooling::get_server_authorized_paths()}
        };
        res.set_content(resp.dump(), "application/json");
    });

    svr.Post("/api/workspace/authorize", [](const httplib::Request& req, httplib::Response& res) {
        json body;
        try { body = json::parse(req.body); }
        catch (...) {
            res.status = 400;
            res.set_content("{\"status\":\"error\",\"error\":\"Invalid JSON\"}", "application/json");
            return;
        }
        std::string raw_path = body.value("path", "");
        bool persist = body.value("persist", false);
        std::string canon_path, err_msg;
        if (!moecher::tooling::authorize_external_path(raw_path, persist, canon_path, err_msg)) {
            res.status = 403;
            json err = {{"status", "error"}, {"error", err_msg}};
            res.set_content(err.dump(), "application/json");
            return;
        }
        json resp = {
            {"status", "ok"},
            {"authorized_path", canon_path},
            {"authorized_paths", moecher::tooling::get_server_authorized_paths()}
        };
        res.set_content(resp.dump(), "application/json");
    });

    svr.Delete("/api/workspace/authorize", [](const httplib::Request& req, httplib::Response& res) {
        std::string raw_path = req.get_param_value("path");
        if (raw_path.empty() && !req.body.empty()) {
            try {
                json body = json::parse(req.body);
                raw_path = body.value("path", "");
            } catch (...) {}
        }
        if (raw_path.empty()) {
            res.status = 400;
            res.set_content("{\"status\":\"error\",\"error\":\"Missing 'path' parameter\"}", "application/json");
            return;
        }
        bool removed = moecher::tooling::revoke_external_path(raw_path);
        json resp = {
            {"status", "ok"},
            {"removed", removed},
            {"authorized_paths", moecher::tooling::get_server_authorized_paths()}
        };
        res.set_content(resp.dump(), "application/json");
    });

    auto enforce_mcp_server_security = [](const moecher::mcp::MCPServerConfig& cfg, httplib::Response& res) -> bool {
        if (!cfg.url.empty()) {
            std::string ssrf_err;
            if (!moecher::tooling::validate_outbound_url_not_private(cfg.url, &ssrf_err)) {
                res.status = 403;
                json err = {{"status", "error"}, {"error", ssrf_err}};
                res.set_content(err.dump(), "application/json");
                return false;
            }
            return true;
        }
#ifndef ENABLE_UNSAFE_HOST_EXEC
        res.status = 403;
        res.set_content("{\"status\":\"error\",\"error\":\"Local stdio MCP process execution is disabled at build time (ENABLE_UNSAFE_HOST_EXEC=OFF).\"}", "application/json");
        return false;
#else
        if (!g_server_exec) {
            res.status = 403;
            res.set_content("{\"status\":\"error\",\"error\":\"Local stdio MCP process execution requires launching moecher with --allow-host-exec.\"}", "application/json");
            return false;
        }
        return true;
#endif
    };

    svr.Post("/v1/mcp/servers", [enforce_mcp_server_security](const httplib::Request& req, httplib::Response& res) {
        json body;
        try { body = json::parse(req.body); }
        catch (...) {
            res.status = 400;
            res.set_content("{\"error\":\"Invalid JSON\"}", "application/json");
            return;
        }
        std::string s_id = body.value("id", "");
        if (s_id.empty() && body.contains("server") && body["server"].is_object() && body["server"].contains("name")) {
            std::string full_name = body["server"]["name"].get<std::string>();
            size_t slash_pos = full_name.find_last_of('/');
            s_id = (slash_pos != std::string::npos) ? full_name.substr(slash_pos + 1) : full_name;
        } else if (s_id.empty() && body.contains("mcpServers") && body["mcpServers"].is_object() && !body["mcpServers"].empty()) {
            s_id = body["mcpServers"].begin().key();
        }
        if (s_id.empty()) {
            res.status = 400;
            res.set_content("{\"error\":\"'id' is required or could not be determined from JSON manifest\"}", "application/json");
            return;
        }
        auto cfg = moecher::mcp::MCPServerConfig::from_json(s_id, body);
        if (!enforce_mcp_server_security(cfg, res)) {
            return;
        }
        std::string old_id = body.value("old_id", "");
        if (!old_id.empty() && old_id != s_id) {
            moecher::mcp::MCPManager::instance().remove_server(old_id);
        }
        bool ok = moecher::mcp::MCPManager::instance().add_or_update_server(cfg, cfg.enabled);
        moecher::mcp::MCPManager::instance().save_config();
        json resp = {
            {"status", ok ? "ok" : "error"},
            {"id", s_id},
            {"servers", moecher::mcp::MCPManager::instance().get_servers_status_json()}
        };
        res.set_content(resp.dump(), "application/json");
    });

    svr.Delete("/v1/mcp/servers", [](const httplib::Request& req, httplib::Response& res) {
        std::string s_id = req.get_param_value("id");
        if (s_id.empty() && !req.body.empty()) {
            try {
                json body = json::parse(req.body);
                s_id = body.value("id", "");
            } catch (...) {}
        }
        if (s_id.empty()) {
            res.status = 400;
            res.set_content("{\"error\":\"'id' parameter is required\"}", "application/json");
            return;
        }
        bool ok = moecher::mcp::MCPManager::instance().remove_server(s_id);
        moecher::mcp::MCPManager::instance().save_config();
        json resp = {
            {"status", ok ? "ok" : "error"},
            {"id", s_id},
            {"servers", moecher::mcp::MCPManager::instance().get_servers_status_json()}
        };
        res.set_content(resp.dump(), "application/json");
    });

    svr.Post("/v1/mcp/servers/restart", [enforce_mcp_server_security](const httplib::Request& req, httplib::Response& res) {
        std::string s_id = req.get_param_value("id");
        if (s_id.empty() && !req.body.empty()) {
            try {
                json body = json::parse(req.body);
                s_id = body.value("id", "");
            } catch (...) {}
        }
        if (s_id.empty()) {
            res.status = 400;
            res.set_content("{\"error\":\"'id' is required\"}", "application/json");
            return;
        }
        moecher::mcp::MCPServerConfig existing_cfg;
        if (moecher::mcp::MCPManager::instance().get_server_config(s_id, existing_cfg)) {
            if (!enforce_mcp_server_security(existing_cfg, res)) {
                return;
            }
        }
        bool ok = moecher::mcp::MCPManager::instance().restart_server(s_id);
        json resp = {
            {"status", ok ? "ok" : "error"},
            {"id", s_id},
            {"servers", moecher::mcp::MCPManager::instance().get_servers_status_json()}
        };
        res.set_content(resp.dump(), "application/json");
    });
    svr.Options("/v1/mcp/servers/restart", [](const httplib::Request&, httplib::Response& res) {
        res.status = 204;
    });

    svr.Post("/v1/mcp/servers/toggle", [enforce_mcp_server_security](const httplib::Request& req, httplib::Response& res) {
        json body;
        try { body = json::parse(req.body); } catch (...) {}
        std::string s_id = body.value("id", req.get_param_value("id"));
        bool enabled = body.value("enabled", true);
        if (s_id.empty()) {
            res.status = 400;
            res.set_content("{\"error\":\"'id' is required\"}", "application/json");
            return;
        }
        if (enabled) {
            moecher::mcp::MCPServerConfig existing_cfg;
            if (moecher::mcp::MCPManager::instance().get_server_config(s_id, existing_cfg)) {
                if (!enforce_mcp_server_security(existing_cfg, res)) {
                    return;
                }
            }
        }
        bool ok = moecher::mcp::MCPManager::instance().toggle_server(s_id, enabled);
        moecher::mcp::MCPManager::instance().save_config();
        json resp = {
            {"status", ok ? "ok" : "error"},
            {"id", s_id},
            {"enabled", enabled},
            {"servers", moecher::mcp::MCPManager::instance().get_servers_status_json()}
        };
        res.set_content(resp.dump(), "application/json");
    });
    svr.Options("/v1/mcp/servers/toggle", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.status = 204;
    });

    svr.Get("/v1/mcp/tools", [](const httplib::Request&, httplib::Response& res) {
        json tools_schema = moecher::mcp::MCPManager::instance().get_openai_tools_schema();
        json body = {
            {"object", "list"},
            {"data", tools_schema}
        };
        res.set_content(body.dump(), "application/json");
    });
    svr.Options("/v1/mcp/tools", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Methods", "GET, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "*");
        res.status = 204;
    });

    // V2 Security Audit Engine Endpoints (/api/audit/pass0, /api/audit/ledger/*, /api/audit/dedup, /api/audit/critic-*, /api/audit/poc-*, /api/audit/render, /api/audit/export/*)
    moecher::audit::register_audit_v2_routes(svr);
}

} // namespace moecher::agentic
