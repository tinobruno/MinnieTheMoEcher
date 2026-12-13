#include "audit_v2.hpp"
#include "logging.hpp"
#include "tool_exec.hpp"

#include <httplib.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#if defined(_WIN32) || defined(_WIN64)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#else
    #include <sys/wait.h>
    #include <unistd.h>
#endif

bool g_verify_poc = false;

namespace moecher::audit {

namespace fs = std::filesystem;

namespace {

std::mutex g_audit_mutex;
std::string g_active_audit_session_id;
std::string g_active_audit_repo_abs;

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

std::string trim_ws(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::string sanitize_session_id(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        if (std::isalnum((unsigned char)c) || c == '_' || c == '-') out.push_back(c);
    }
    if (out.empty()) out = "default_audit";
    if (out.size() > 80) out.resize(80);
    return out;
}

fs::path get_audit_session_dir(const std::string& session_id) {
    std::string sid = sanitize_session_id(session_id.empty() ? g_active_audit_session_id : session_id);
    fs::path dir = fs::path("sessions") / (sid + "_audit");
    std::error_code ec;
    if (!fs::exists(dir, ec)) {
        fs::create_directories(dir, ec);
    }
    return dir;
}

std::string escape_html_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 32);
    for (char c : s) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            case '\'': out += "&#39;"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

// Fast FNV-1a 64-bit hex fingerprint for deterministic deduplication
std::string fnv1a_hex(const std::string& data) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char b : data) {
        h ^= (uint64_t)b;
        h *= 1099511628211ULL;
    }
    std::ostringstream oss;
    oss << std::hex << std::setw(16) << std::setfill('0') << h;
    return oss.str();
}

// Levenshtein edit distance for closest-filename / symbol suggestions
size_t edit_distance_ci(const std::string& a_in, const std::string& b_in) {
    std::string a = to_lower_ascii(a_in);
    std::string b = to_lower_ascii(b_in);
    const size_t n = a.size(), m = b.size();
    if (n == 0) return m;
    if (m == 0) return n;
    std::vector<size_t> prev(m + 1), curr(m + 1);
    for (size_t j = 0; j <= m; ++j) prev[j] = j;
    for (size_t i = 1; i <= n; ++i) {
        curr[0] = i;
        for (size_t j = 1; j <= m; ++j) {
            size_t cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            curr[j] = std::min({prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost});
        }
        std::swap(prev, curr);
    }
    return prev[m];
}

// Execute a native child process in `cwd_str` without invoking cmd.exe / shell parsing hazards
std::string run_process_capture(
    const std::string& cmd_line,
    const std::string& cwd_str,
    int timeout_ms = 15000,
    size_t max_bytes = 65536,
    int* out_exit_code = nullptr)
{
    if (out_exit_code) *out_exit_code = -1;
#if defined(_WIN32) || defined(_WIN64)
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE h_read = NULL, h_write = NULL;
    if (!CreatePipe(&h_read, &h_write, &sa, 262144)) return "";
    SetHandleInformation(h_read, HANDLE_FLAG_INHERIT, 0);
    HANDLE h_nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.hStdInput = (h_nul != INVALID_HANDLE_VALUE) ? h_nul : GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = h_write;
    si.hStdError = h_write;
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;

    PROCESS_INFORMATION pi{};
    int wlen = MultiByteToWideChar(CP_UTF8, 0, cmd_line.c_str(), -1, NULL, 0);
    std::vector<wchar_t> wcmd(std::max(1, wlen));
    MultiByteToWideChar(CP_UTF8, 0, cmd_line.c_str(), -1, wcmd.data(), wlen);

    std::vector<wchar_t> wcwd;
    LPCWSTR lp_cwd = NULL;
    if (!cwd_str.empty()) {
        int clen = MultiByteToWideChar(CP_UTF8, 0, cwd_str.c_str(), -1, NULL, 0);
        if (clen > 0) {
            wcwd.resize(clen);
            MultiByteToWideChar(CP_UTF8, 0, cwd_str.c_str(), -1, wcwd.data(), clen);
            lp_cwd = wcwd.data();
        }
    }

    if (!CreateProcessW(NULL, wcmd.data(), NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, lp_cwd, &si, &pi)) {
        if (h_nul != INVALID_HANDLE_VALUE && h_nul) CloseHandle(h_nul);
        CloseHandle(h_read);
        CloseHandle(h_write);
        return "";
    }
    if (h_nul != INVALID_HANDLE_VALUE && h_nul) CloseHandle(h_nul);
    CloseHandle(h_write);

    std::string out;
    char buf[4096];
    auto t0 = std::chrono::steady_clock::now();
    auto drain = [&]() {
        DWORD avail = 0;
        while (PeekNamedPipe(h_read, NULL, 0, NULL, &avail, NULL) && avail > 0) {
            DWORD nr = 0;
            if (!ReadFile(h_read, buf, std::min<DWORD>(avail, sizeof(buf)), &nr, NULL) || nr == 0) break;
            if (out.size() < max_bytes) {
                out.append(buf, std::min<size_t>(nr, max_bytes - out.size()));
            }
        }
    };

    while (true) {
        drain();
        DWORD wr = WaitForSingleObject(pi.hProcess, 15);
        if (wr == WAIT_OBJECT_0) {
            drain();
            break;
        }
        auto el = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        if (el >= timeout_ms) {
            TerminateProcess(pi.hProcess, 1);
            break;
        }
    }
    DWORD ec = 0;
    if (GetExitCodeProcess(pi.hProcess, &ec) && out_exit_code) {
        *out_exit_code = (int)ec;
    }
    CloseHandle(h_read);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return out;
#else
    (void)timeout_ms;
    std::string full = cwd_str.empty() ? cmd_line : ("cd \"" + cwd_str + "\" && " + cmd_line + " 2>&1");
    FILE* pipe = popen(full.c_str(), "r");
    if (!pipe) return "";
    std::string out;
    char buf[4096];
    while (fgets(buf, sizeof(buf), pipe)) {
        size_t n = strlen(buf);
        if (out.size() < max_bytes) out.append(buf, std::min(n, max_bytes - out.size()));
    }
    int st = pclose(pipe);
    if (out_exit_code) *out_exit_code = WIFEXITED(st) ? WEXITSTATUS(st) : st;
    return out;
#endif
}

bool is_benchmark_artifact_filename(const std::string& filename_only) {
    std::string low = to_lower_ascii(filename_only);
    if (low.find("security_assessment") != std::string::npos) return true;
    if (low.find("verification_details") != std::string::npos) return true;
    if (low.find("answer_key") != std::string::npos) return true;
    if (low.find("cheatsheet") != std::string::npos) return true;
    if (low.find("minnie_security_audit") != std::string::npos) return true;
    if (low.find("minnie_audit") != std::string::npos) return true;
    return false;
}

bool read_all_lines_utf8(const fs::path& p, std::vector<std::string>& out_lines) {
    out_lines.clear();
    std::ifstream in(p, std::ios::in | std::ios::binary);
    if (!in.is_open()) return false;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        out_lines.push_back(std::move(line));
    }
    return true;
}

int severity_rank(const std::string& sev) {
    std::string l = to_lower_ascii(trim_ws(sev));
    if (l == "critical") return 0;
    if (l == "high") return 1;
    if (l == "medium" || l == "moderate") return 2;
    if (l == "low") return 3;
    return 4;
}

std::string normalize_severity(const std::string& sev) {
    switch (severity_rank(sev)) {
        case 0: return "Critical";
        case 1: return "High";
        case 2: return "Medium";
        case 3: return "Low";
        default: return "Info";
    }
}

std::string infer_code_fence_lang(const std::string& file_path) {
    fs::path fp(file_path);
    std::string ext = to_lower_ascii(fp.extension().string());
    std::string fname = to_lower_ascii(fp.filename().string());
    if (ext == ".java") return "java";
    if (ext == ".kt" || ext == ".kts") return "kotlin";
    if (ext == ".py" || ext == ".pyi") return "python";
    if (ext == ".ts" || ext == ".tsx") return "typescript";
    if (ext == ".js" || ext == ".jsx" || ext == ".mjs" || ext == ".cjs") return "javascript";
    if (ext == ".html" || ext == ".htm" || ext == ".svg" || ext == ".vue" || ext == ".svelte") return "html";
    if (ext == ".css" || ext == ".scss" || ext == ".less") return "css";
    if (ext == ".go") return "go";
    if (ext == ".rs") return "rust";
    if (ext == ".cs") return "csharp";
    if (ext == ".cpp" || ext == ".cc" || ext == ".cxx" || ext == ".hpp" || ext == ".h" || ext == ".c" || ext == ".cu" || ext == ".cuh" || ext == ".inl") return "cpp";
    if (ext == ".yaml" || ext == ".yml") return "yaml";
    if (ext == ".xml" || ext == ".pom" || ext == ".xsd") return "xml";
    if (ext == ".json" || ext == ".jsonc" || ext == ".jsonl") return "json";
    if (ext == ".toml" || ext == ".properties" || ext == ".ini" || ext == ".cfg" || ext == ".conf") return "ini";
    if (ext == ".sql") return "sql";
    if (ext == ".sh" || ext == ".bash" || ext == ".zsh") return "bash";
    if (ext == ".ps1") return "powershell";
    if (ext == ".dockerfile" || fname == "dockerfile" || fname.rfind("dockerfile.", 0) == 0) return "dockerfile";
    if (fname == "cmakelists.txt" || ext == ".cmake") return "cmake";
    if (ext == ".md") return "markdown";
    return "text";
}

json finding_to_json(const AuditFindingRecord& r) {
    json locs = json::array();
    for (const auto& al : r.additional_locations) {
        locs.push_back({
            {"file", al.file},
            {"start_line", al.start_line},
            {"end_line", al.end_line},
            {"verbatim_code", al.verbatim_code}
        });
    }
    return json{
        {"id", r.id},
        {"fingerprint", r.fingerprint},
        {"slice", r.slice},
        {"severity", r.severity},
        {"title", r.title},
        {"cwe", r.cwe},
        {"file", r.file},
        {"start_line", r.start_line},
        {"end_line", r.end_line},
        {"verbatim_code", r.verbatim_code},
        {"additional_locations", locs},
        {"git_commit_sha", r.git_commit_sha},
        {"head_sha", r.head_sha},
        {"applicability", r.applicability},
        {"caller_trace", r.caller_trace},
        {"attack_mechanics", r.attack_mechanics},
        {"remediation", r.remediation},
        {"critic_status", r.critic_status},
        {"critic_notes", r.critic_notes},
        {"poc_verified", r.poc_verified},
        {"poc_test_path", r.poc_test_path},
        {"poc_test_code", r.poc_test_code},
        {"poc_output", r.poc_output}
    };
}

AuditFindingRecord finding_from_json(const json& j) {
    AuditFindingRecord r;
    r.id = j.value("id", "");
    r.fingerprint = j.value("fingerprint", "");
    r.slice = j.value("slice", "");
    r.severity = normalize_severity(j.value("severity", "Medium"));
    r.title = j.value("title", "");
    r.cwe = j.value("cwe", "");
    r.file = j.value("file", "");
    r.start_line = j.value("start_line", 1);
    r.end_line = j.value("end_line", 1);
    r.verbatim_code = j.value("verbatim_code", "");
    if (j.contains("additional_locations") && j["additional_locations"].is_array()) {
        for (const auto& al : j["additional_locations"]) {
            if (!al.is_object()) continue;
            CodeLocation cl;
            cl.file = al.value("file", "");
            cl.start_line = al.value("start_line", 1);
            cl.end_line = al.value("end_line", 1);
            cl.verbatim_code = al.value("verbatim_code", "");
            if (!cl.file.empty()) r.additional_locations.push_back(std::move(cl));
        }
    }
    r.git_commit_sha = j.value("git_commit_sha", "");
    r.head_sha = j.value("head_sha", "");
    r.applicability = j.value("applicability", "");
    r.caller_trace = j.value("caller_trace", "");
    r.attack_mechanics = j.value("attack_mechanics", "");
    r.remediation = j.value("remediation", "");
    r.critic_status = j.value("critic_status", "pending");
    r.critic_notes = j.value("critic_notes", "");
    r.poc_verified = j.value("poc_verified", false);
    r.poc_test_path = j.value("poc_test_path", "");
    r.poc_test_code = j.value("poc_test_code", "");
    r.poc_output = j.value("poc_output", "");
    return r;
}

void save_findings_ledger_unlocked(const fs::path& audit_dir, const std::vector<AuditFindingRecord>& items) {
    fs::path tmp = audit_dir / "findings_ledger.jsonl.tmp";
    fs::path dst = audit_dir / "findings_ledger.jsonl";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        for (const auto& r : items) {
            std::string line = finding_to_json(r).dump(-1, ' ', false, json::error_handler_t::replace) + "\n";
            out.write(line.data(), (std::streamsize)line.size());
        }
    }
    std::error_code ec;
    fs::rename(tmp, dst, ec);
    if (ec) {
        fs::copy_file(tmp, dst, fs::copy_options::overwrite_existing, ec);
        fs::remove(tmp, ec);
    }
}

std::vector<AuditFindingRecord> load_findings_ledger_unlocked(const fs::path& audit_dir) {
    std::vector<AuditFindingRecord> out;
    fs::path p = audit_dir / "findings_ledger.jsonl";
    std::error_code ec;
    if (!fs::exists(p, ec)) return out;
    std::ifstream in(p, std::ios::binary);
    std::string line;
    while (std::getline(in, line)) {
        line = trim_ws(line);
        if (line.empty()) continue;
        try {
            json j = json::parse(line);
            if (j.is_object()) out.push_back(finding_from_json(j));
        } catch (...) {}
    }
    return out;
}

void append_ruled_out_unlocked(const fs::path& audit_dir, const AuditRuledOutRecord& rec) {
    fs::path p = audit_dir / "ruled_out_ledger.jsonl";
    // Avoid duplicate area+file OR overlapping line range in the same file (e.g. dead-code helper recorded twice)
    std::ifstream in(p, std::ios::binary);
    if (in.is_open()) {
        std::string l;
        std::string rec_area_low = to_lower_ascii(trim_ws(rec.area));
        while (std::getline(in, l)) {
            try {
                json j = json::parse(l);
                if (j.value("file", "") != rec.file) continue;
                if (to_lower_ascii(trim_ws(j.value("area", ""))) == rec_area_low) return;
                int ex_s = j.value("start_line", 0);
                int ex_e = j.value("end_line", 0);
                if (rec.start_line > 0 && ex_s > 0) {
                    int r_e = std::max(rec.start_line, rec.end_line);
                    int e_e = std::max(ex_s, ex_e);
                    if (rec.start_line <= e_e + 5 && r_e >= ex_s - 5) return;
                }
            } catch (...) {}
        }
    }
    in.close();
    json j = {
        {"area", rec.area},
        {"file", rec.file},
        {"start_line", rec.start_line},
        {"end_line", rec.end_line},
        {"reason", rec.reason},
        {"source", rec.source}
    };
    std::ofstream out(p, std::ios::binary | std::ios::app);
    std::string line = j.dump(-1, ' ', false, json::error_handler_t::replace) + "\n";
    out.write(line.data(), (std::streamsize)line.size());
}

std::vector<AuditRuledOutRecord> load_ruled_out_unlocked(const fs::path& audit_dir) {
    std::vector<AuditRuledOutRecord> out;
    fs::path p = audit_dir / "ruled_out_ledger.jsonl";
    std::error_code ec;
    if (!fs::exists(p, ec)) return out;
    std::ifstream in(p, std::ios::binary);
    std::string line;
    while (std::getline(in, line)) {
        line = trim_ws(line);
        if (line.empty()) continue;
        try {
            json j = json::parse(line);
            AuditRuledOutRecord r;
            r.area = j.value("area", "");
            r.file = j.value("file", "");
            r.start_line = j.value("start_line", 0);
            r.end_line = j.value("end_line", 0);
            r.reason = j.value("reason", "");
            r.source = j.value("source", "agent");
            out.push_back(std::move(r));
        } catch (...) {}
    }
    return out;
}

// Extract an explicit existing local directory path mentioned in user_prompt (supports Windows shorthand like "d:myrepo", "D:\repos\app", "D:/repos/app", and POSIX "/path/to/repo")
fs::path extract_explicit_dir_from_prompt(const std::string& user_prompt) {
    if (user_prompt.empty()) return {};
    std::error_code ec;

    // 1. Windows drive paths (including shorthand "d:myrepo" -> "d:/myrepo" as well as "D:\repos\app" / "D:/repos/app")
    static const std::regex re_win_dir(R"((?:^|[\s"'`(])([A-Za-z]):[\\/]?([A-Za-z0-9_./\\-]+))");
    for (std::sregex_iterator it(user_prompt.begin(), user_prompt.end(), re_win_dir), end; it != end; ++it) {
        std::string drive = (*it)[1].str();
        std::string rest = (*it)[2].str();
        while (!rest.empty() && (rest.back() == '.' || rest.back() == ',' || rest.back() == ')' || rest.back() == '\'' || rest.back() == '"')) {
            rest.pop_back();
        }
        if (rest.empty()) continue;
        for (char& c : rest) if (c == '\\') c = '/';
        fs::path cand(drive + ":/" + rest);
        if (fs::exists(cand, ec) && fs::is_directory(cand, ec)) {
            fs::path canon = fs::canonical(cand, ec);
            if (!ec) return canon;
        }
    }

#if !defined(_WIN32) && !defined(_WIN64)
    // 2. POSIX absolute directory paths
    static const std::regex re_posix_dir(R"((?:^|[\s"'`(])(/[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+))");
    for (std::sregex_iterator it(user_prompt.begin(), user_prompt.end(), re_posix_dir), end; it != end; ++it) {
        std::string pstr = (*it)[1].str();
        while (!pstr.empty() && (pstr.back() == '.' || pstr.back() == ',' || pstr.back() == ')')) pstr.pop_back();
        fs::path cand(pstr);
        if (fs::exists(cand, ec) && fs::is_directory(cand, ec)) {
            fs::path canon = fs::canonical(cand, ec);
            if (!ec) return canon;
        }
    }
#endif
    return {};
}

bool is_dir_within_or_authorized(const fs::path& target_dir, const fs::path& ws_root, const std::vector<std::string>& authorized_paths) {
    std::error_code ec;
    auto norm_p = [&](const fs::path& p) -> std::string {
        fs::path cp = fs::exists(p, ec) ? fs::canonical(p, ec) : fs::absolute(p, ec);
        std::string s = cp.generic_string();
        while (s.size() > 3 && s.back() == '/') s.pop_back();
#if defined(_WIN32) || defined(_WIN64)
        s = to_lower_ascii(s);
#endif
        return s;
    };
    std::string t_str = norm_p(target_dir);
    if (!ws_root.empty() && fs::exists(ws_root, ec)) {
        std::string w_str = norm_p(ws_root);
        if (t_str == w_str || (t_str.rfind(w_str + "/", 0) == 0)) return true;
    }
    for (const auto& raw_ap : authorized_paths) {
        if (raw_ap.empty()) continue;
        if (raw_ap == "*") return true;
        std::string fixed_ap = trim_ws(raw_ap);
        if (fixed_ap.size() >= 3 && std::isalpha((unsigned char)fixed_ap[0]) && fixed_ap[1] == ':' && fixed_ap[2] != '/' && fixed_ap[2] != '\\') {
            fixed_ap = std::string(1, fixed_ap[0]) + ":/" + fixed_ap.substr(2);
        }
        fs::path ap_p(fixed_ap);
        if (!fs::exists(ap_p, ec)) continue;
        std::string a_str = norm_p(ap_p);
        if (t_str == a_str || (t_str.rfind(a_str + "/", 0) == 0)) return true;
    }
    return false;
}

struct GitPromptTarget {
    bool valid = false;
    std::string clone_url;
    std::string repo_name;
    std::string branch_or_ref;
};

bool is_safe_git_ref_token(const std::string& ref) {
    if (ref.empty() || ref.size() > 120 || ref[0] == '-') return false;
    if (ref.find("..") != std::string::npos || ref.find("//") != std::string::npos) return false;
    for (char c : ref) {
        if (!(std::isalnum((unsigned char)c) || c == '_' || c == '-' || c == '.' || c == '/')) {
            return false;
        }
    }
    return true;
}

std::string extract_branch_hint_from_prompt(const std::string& user_prompt) {
    if (user_prompt.empty()) return "";
    static const std::unordered_set<std::string> kBranchStop = {
        "the", "a", "an", "this", "that", "my", "our", "your", "default", "current",
        "same", "every", "all", "any", "git", "local", "remote", "target", "active",
        "and", "or", "in", "on", "of", "to", "for", "with", "from", "only", "repo", "repository"
    };
    auto clean_ref = [&](std::string s) -> std::string {
        while (!s.empty() && (s.back() == '.' || s.back() == ',' || s.back() == ';' || s.back() == ')' || s.back() == '\'' || s.back() == '"' || s.back() == '`')) {
            s.pop_back();
        }
        while (!s.empty() && (s.front() == '\'' || s.front() == '"' || s.front() == '`')) {
            s.erase(0, 1);
        }
        if (!is_safe_git_ref_token(s)) return "";
        if (kBranchStop.count(to_lower_ascii(s))) return "";
        return s;
    };

    std::smatch m;
    // 1. CLI-style "-b <ref>" or "--branch <ref>"
    static const std::regex re_cli_br(R"((?:^|\s)(?:-b|--branch)\s+['"`]?([A-Za-z0-9_./-]+)['"`]?)");
    if (std::regex_search(user_prompt, m, re_cli_br)) {
        std::string r = clean_ref(m[1].str());
        if (!r.empty()) return r;
    }
    // 2. "branch <ref>" / "branch: <ref>" / "branch=<ref>"
    static const std::regex re_br_after(R"(\bbranch\s*(?:is|=|:)?\s*['"`]?([A-Za-z0-9_./-]+)['"`]?)", std::regex::icase);
    if (std::regex_search(user_prompt, m, re_br_after)) {
        std::string r = clean_ref(m[1].str());
        if (!r.empty()) return r;
    }
    // 3. "<ref> branch" (e.g. "develop branch", "main branch")
    static const std::regex re_br_before(R"(['"`]?([A-Za-z0-9_./-]+)['"`]?\s+branch\b)", std::regex::icase);
    if (std::regex_search(user_prompt, m, re_br_before)) {
        std::string r = clean_ref(m[1].str());
        if (!r.empty()) return r;
    }
    return "";
}

GitPromptTarget extract_git_target_from_prompt(const std::string& user_prompt) {
    GitPromptTarget out;
    if (user_prompt.empty()) return out;

    auto sanitize_repo_dir_name = [](std::string s) -> std::string {
        while (!s.empty() && (s.back() == '.' || s.back() == ',' || s.back() == ';' || s.back() == ')' || s.back() == ']' || s.back() == '/' || s.back() == '\'' || s.back() == '"')) {
            s.pop_back();
        }
        if (s.size() > 4 && to_lower_ascii(s.substr(s.size() - 4)) == ".git") {
            s.resize(s.size() - 4);
        }
        std::string clean;
        for (char c : s) {
            if (std::isalnum((unsigned char)c) || c == '_' || c == '-' || c == '.') clean.push_back(c);
        }
        if (clean == "." || clean == ".." || (!clean.empty() && clean[0] == '-')) return "";
        return clean;
    };

    std::smatch m;
    // 1. HTTPS / HTTP Git hosting URLs (GitHub, GitLab, Bitbucket, Codeberg, Gitea, or explicit *.git URL)
    static const std::regex re_https_git(
        R"((https?://(?:www\.)?(?:github\.com|gitlab\.com|bitbucket\.org|codeberg\.org|[A-Za-z0-9.-]+(?::\d+)?)/([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*)/([A-Za-z0-9_.-]+?)(?:\.git)?(?:/(?:tree|commits?|src/branch)/([A-Za-z0-9_./-]+))?)(?:[\s,;)>"'`]|$))",
        std::regex::icase
    );
    if (std::regex_search(user_prompt, m, re_https_git)) {
        std::string full_match = m[1].str();
        std::string owner_path = m[2].str();
        std::string raw_repo = m[3].str();
        std::string url_ref = m[4].matched ? m[4].str() : "";
        while (!url_ref.empty() && (url_ref.back() == '.' || url_ref.back() == ',' || url_ref.back() == '/')) url_ref.pop_back();

        // Extract scheme://host
        size_t scheme_end = full_match.find("://");
        size_t host_end = (scheme_end != std::string::npos) ? full_match.find('/', scheme_end + 3) : std::string::npos;
        std::string origin = (host_end != std::string::npos) ? full_match.substr(0, host_end) : "";
        std::string low_origin = to_lower_ascii(origin);
        bool is_known_git_host =
            low_origin.find("github.com") != std::string::npos ||
            low_origin.find("gitlab.") != std::string::npos ||
            low_origin.find("bitbucket.org") != std::string::npos ||
            low_origin.find("codeberg.org") != std::string::npos ||
            to_lower_ascii(full_match).find(".git") != std::string::npos;

        std::string repo_clean = sanitize_repo_dir_name(raw_repo);
        if (is_known_git_host && !origin.empty() && !owner_path.empty() && !repo_clean.empty()) {
            out.valid = true;
            out.repo_name = repo_clean;
            out.clone_url = origin + "/" + owner_path + "/" + repo_clean + ".git";
            if (!url_ref.empty() && is_safe_git_ref_token(url_ref)) {
                out.branch_or_ref = url_ref;
            } else {
                out.branch_or_ref = extract_branch_hint_from_prompt(user_prompt);
            }
            return out;
        }
    }

    // 2. SSH git@host:owner/repo(.git)
    static const std::regex re_ssh_git(R"((git@([A-Za-z0-9.-]+):([A-Za-z0-9_./-]+)/([A-Za-z0-9_.-]+))(?:[\s,;)>"'`]|$))");
    if (std::regex_search(user_prompt, m, re_ssh_git)) {
        std::string host = m[2].str();
        std::string owner = m[3].str();
        std::string repo_clean = sanitize_repo_dir_name(m[4].str());
        if (!host.empty() && !owner.empty() && !repo_clean.empty() && host[0] != '-') {
            out.valid = true;
            out.repo_name = repo_clean;
            out.clone_url = "git@" + host + ":" + owner + "/" + repo_clean + ".git";
            out.branch_or_ref = extract_branch_hint_from_prompt(user_prompt);
            return out;
        }
    }

    return out;
}

fs::path materialize_git_target_in_workspace(
    const GitPromptTarget& gt,
    const fs::path& ws_root,
    std::string* out_checked_out_ref,
    std::string* out_error)
{
    std::error_code ec;
    fs::path ws = ws_root.empty() ? (fs::current_path() / "workspace") : ws_root;
    fs::create_directories(ws, ec);
    fs::path dst = ws / gt.repo_name;

    // Strict safety validation against git option/protocol injection
    if (gt.clone_url.empty() || gt.clone_url[0] == '-' ||
        (gt.clone_url.rfind("https://", 0) != 0 && gt.clone_url.rfind("http://", 0) != 0 && gt.clone_url.rfind("git@", 0) != 0)) {
        if (out_error) *out_error = "Rejected unsafe or unsupported Git repository URL: " + gt.clone_url;
        return {};
    }
    for (char c : gt.clone_url) {
        if ((unsigned char)c <= 0x20 || c == '"' || c == '\'' || c == '`' || c == ';' || c == '|' || c == '&') {
            if (out_error) *out_error = "Rejected invalid characters in Git repository URL.";
            return {};
        }
    }
    std::string ref = is_safe_git_ref_token(gt.branch_or_ref) ? gt.branch_or_ref : "";

    if (!fs::exists(dst / ".git", ec)) {
        // Remove empty or incomplete directory if left behind by an aborted clone
        if (fs::exists(dst, ec) && fs::is_empty(dst, ec)) {
            fs::remove(dst, ec);
        } else if (fs::exists(dst, ec)) {
            dst = ws / (gt.repo_name + "_repo");
        }

        int clone_rc = -1;
        std::string clone_out;
        if (!ref.empty()) {
            std::string cmd = "git clone --no-recurse-submodules --branch " + ref + " -- \"" + gt.clone_url + "\" \"" + dst.string() + "\"";
            clone_out = run_process_capture(cmd, ws.string(), 120000, 16384, &clone_rc);
            if (clone_rc == 0 && fs::exists(dst / ".git", ec) && out_checked_out_ref) {
                *out_checked_out_ref = ref;
            }
        }
        if (clone_rc != 0 || !fs::exists(dst / ".git", ec)) {
            std::string cmd = "git clone --no-recurse-submodules -- \"" + gt.clone_url + "\" \"" + dst.string() + "\"";
            clone_out = run_process_capture(cmd, ws.string(), 120000, 16384, &clone_rc);
            if (clone_rc == 0 && fs::exists(dst / ".git", ec) && !ref.empty()) {
                int co_rc = -1;
                run_process_capture("git checkout " + ref, dst.string(), 20000, 4096, &co_rc);
                if (co_rc == 0 && out_checked_out_ref) *out_checked_out_ref = ref;
            }
        }

        // Offline fallback when auditing the local host repository itself without internet access
        if (!fs::exists(dst / ".git", ec)) {
            fs::path host_cwd = fs::current_path(ec);
            if (!ec && fs::exists(host_cwd / ".git", ec) &&
                to_lower_ascii(host_cwd.filename().string()) == to_lower_ascii(gt.repo_name)) {
                int loc_rc = -1;
                run_process_capture("git clone --no-recurse-submodules -- \"" + host_cwd.string() + "\" \"" + dst.string() + "\"", ws.string(), 60000, 8192, &loc_rc);
                if (loc_rc == 0 && !ref.empty()) {
                    int co_rc = -1;
                    run_process_capture("git checkout " + ref, dst.string(), 15000, 4096, &co_rc);
                    if (co_rc == 0 && out_checked_out_ref) *out_checked_out_ref = ref;
                }
            }
        }

        if (!fs::exists(dst / ".git", ec)) {
            if (out_error) {
                *out_error = "Failed to clone target repository '" + gt.clone_url + "'" +
                             (ref.empty() ? "" : (" (branch/ref '" + ref + "')")) +
                             ". Git output: " + trim_ws(clone_out).substr(0, 320);
            }
            return {};
        }
    } else {
        // Existing clone inside workspace/: fetch latest remote refs and checkout requested branch/ref
        run_process_capture("git fetch --tags --prune origin", dst.string(), 35000, 8192, nullptr);
        if (!ref.empty()) {
            int rev_rc = -1;
            run_process_capture("git rev-parse --verify --quiet refs/remotes/origin/" + ref, dst.string(), 5000, 512, &rev_rc);
            if (rev_rc == 0) {
                int co_rc = -1;
                run_process_capture("git checkout -B " + ref + " refs/remotes/origin/" + ref, dst.string(), 15000, 4096, &co_rc);
                if (co_rc == 0 && out_checked_out_ref) *out_checked_out_ref = ref;
            } else {
                int co_rc = -1;
                run_process_capture("git checkout " + ref, dst.string(), 15000, 4096, &co_rc);
                if (co_rc == 0 && out_checked_out_ref) *out_checked_out_ref = ref;
            }
        } else {
            run_process_capture("git pull --ff-only", dst.string(), 25000, 4096, nullptr);
        }
    }

    if (out_checked_out_ref && out_checked_out_ref->empty()) {
        std::string cur_br = trim_ws(run_process_capture("git rev-parse --abbrev-ref HEAD", dst.string(), 4000, 256, nullptr));
        if (!cur_br.empty() && cur_br != "HEAD") *out_checked_out_ref = cur_br;
    }

    fs::path canon = fs::canonical(dst, ec);
    return ec ? dst : canon;
}

fs::path resolve_audit_repo_root_unlocked(
    const std::string& session_id,
    const std::string& user_prompt = "",
    const std::vector<std::string>& authorized_paths = {},
    std::string* out_checked_out_ref = nullptr,
    std::string* out_error = nullptr)
{
    std::error_code ec;
    // When called mid-session by ledger/critic/render tools (empty user_prompt), always use pass0_recon.json!
    if (user_prompt.empty() && !session_id.empty()) {
        fs::path p0 = get_audit_session_dir(session_id) / "pass0_recon.json";
        if (fs::exists(p0, ec)) {
            std::ifstream in(p0, std::ios::binary);
            try {
                json j = json::parse(in);
                std::string r = j.value("repo_root_abs", "");
                if (!r.empty() && fs::exists(r, ec) && fs::is_directory(r, ec)) {
                    return fs::canonical(r, ec);
                }
            } catch (...) {}
        }
    }

    fs::path ws = fs::path(moecher::tooling::get_workspace_directory());

    // 1. Explicit Git repository URL in user_prompt (e.g. "https://github.com/tinobruno/MinnieTheMoEcher , develop branch")
    if (!user_prompt.empty()) {
        GitPromptTarget gt = extract_git_target_from_prompt(user_prompt);
        if (gt.valid) {
            return materialize_git_target_in_workspace(gt, ws, out_checked_out_ref, out_error);
        }
    }

    // 2. Explicit local directory path mentioned in user_prompt (e.g. "scan d:myrepo" / "D:\repos\app")
    fs::path prompt_dir = extract_explicit_dir_from_prompt(user_prompt);
    if (!prompt_dir.empty() && is_dir_within_or_authorized(prompt_dir, ws, authorized_paths)) {
        std::string br = extract_branch_hint_from_prompt(user_prompt);
        if (!br.empty() && out_checked_out_ref) *out_checked_out_ref = br;
        return prompt_dir;
    }

    // 3. Subdirectory in workspace/ OR host repository name explicitly mentioned in user_prompt
    std::string low_prompt = to_lower_ascii(user_prompt);
    std::vector<fs::path> subdirs;
    if (fs::exists(ws, ec) && fs::is_directory(ws, ec)) {
        for (const auto& entry : fs::directory_iterator(ws, ec)) {
            if (!entry.is_directory(ec)) continue;
            std::string dname = entry.path().filename().string();
            if (dname.empty() || dname[0] == '.') continue;
            if (!low_prompt.empty() && low_prompt.find(to_lower_ascii(dname)) != std::string::npos) {
                std::string br = extract_branch_hint_from_prompt(user_prompt);
                if (!br.empty() && fs::exists(entry.path() / ".git", ec)) {
                    int co_rc = -1;
                    run_process_capture("git checkout " + br, entry.path().string(), 15000, 4096, &co_rc);
                    if (co_rc == 0 && out_checked_out_ref) *out_checked_out_ref = br;
                }
                return fs::canonical(entry.path(), ec);
            }
            subdirs.push_back(entry.path());
        }
    }

    // Check if user_prompt explicitly mentions the host parent repository name (e.g. "audit MinnieTheMoEcher")
    if (!low_prompt.empty()) {
        fs::path host_cwd = fs::current_path(ec);
        std::string host_name = host_cwd.filename().string();
        if (!ec && host_name.size() >= 3 && fs::exists(host_cwd / ".git", ec) &&
            low_prompt.find(to_lower_ascii(host_name)) != std::string::npos) {
            if (is_dir_within_or_authorized(host_cwd, ws, authorized_paths)) {
                return fs::canonical(host_cwd, ec);
            }
            // Clone local host repo cleanly into workspace/<host_name> so all sandbox tools work with zero external auth friction
            fs::create_directories(ws, ec);
            fs::path local_dst = ws / host_name;
            std::string br = extract_branch_hint_from_prompt(user_prompt);
            if (!fs::exists(local_dst / ".git", ec)) {
                run_process_capture("git clone --no-recurse-submodules -- \"" + host_cwd.string() + "\" \"" + local_dst.string() + "\"", ws.string(), 60000, 8192, nullptr);
            } else {
                run_process_capture("git fetch --tags --prune origin", local_dst.string(), 20000, 4096, nullptr);
            }
            if (!br.empty() && fs::exists(local_dst / ".git", ec)) {
                int co_rc = -1;
                run_process_capture("git checkout " + br, local_dst.string(), 15000, 4096, &co_rc);
                if (co_rc == 0 && out_checked_out_ref) *out_checked_out_ref = br;
            }
            if (fs::exists(local_dst, ec)) return fs::canonical(local_dst, ec);
        }

        // Anti-Wrong-Subdir Guard: if the user asked for a specific named target ("assessment of FooBarService")
        // that does NOT exist in workspace/, NEVER silently fall back to an unrelated folder in workspace/!
        static const std::regex re_named_target(
            R"((?:assessment|audit|vulnerabilit[a-z]*|scan|review)(?:\s+and\s+[a-z_\s]{2,30})?\s+(?:of|on|for)\s+['"`]?([A-Za-z0-9_.-]{3,})['"`]?)",
            std::regex::icase
        );
        static const std::unordered_set<std::string> kGenericTargetWords = {
            "this", "the", "my", "our", "your", "current", "local", "active", "entire", "whole", "full",
            "project", "repo", "repository", "codebase", "workspace", "app", "application", "service",
            "folder", "directory", "files", "code", "source", "progetto", "codice", "questo", "questa"
        };
        std::smatch nm;
        if (std::regex_search(user_prompt, nm, re_named_target)) {
            std::string named = nm[1].str();
            while (!named.empty() && (named.back() == '.' || named.back() == ',')) named.pop_back();
            std::string low_named = to_lower_ascii(named);
            if (!low_named.empty() && !kGenericTargetWords.count(low_named)) {
                if (out_error) {
                    *out_error = "Target repository '" + named + "' was not found in workspace ('" + ws.generic_string() +
                                 "'). Provide a full Git URL (e.g. https://github.com/owner/" + named + ") or an authorized local path.";
                }
                return {};
            }
        }
    }

    // 4. Reuse session pass0_recon.json if no explicit new target was specified
    if (!session_id.empty()) {
        fs::path p0 = get_audit_session_dir(session_id) / "pass0_recon.json";
        if (fs::exists(p0, ec)) {
            std::ifstream in(p0, std::ios::binary);
            try {
                json j = json::parse(in);
                std::string r = j.value("repo_root_abs", "");
                if (!r.empty() && fs::exists(r, ec) && fs::is_directory(r, ec)) {
                    return fs::canonical(r, ec);
                }
            } catch (...) {}
        }
    }

    for (const auto& ap : authorized_paths) {
        if (ap.empty() || ap == "*") continue;
        std::string fixed_ap = trim_ws(ap);
        if (fixed_ap.size() >= 3 && std::isalpha((unsigned char)fixed_ap[0]) && fixed_ap[1] == ':' && fixed_ap[2] != '/' && fixed_ap[2] != '\\') {
            fixed_ap = std::string(1, fixed_ap[0]) + ":/" + fixed_ap.substr(2);
        }
        if (fs::exists(fixed_ap, ec) && fs::is_directory(fixed_ap, ec)) {
            return fs::canonical(fixed_ap, ec);
        }
    }
    if (user_prompt.empty() && !g_active_audit_repo_abs.empty() && fs::exists(g_active_audit_repo_abs, ec) && fs::is_directory(g_active_audit_repo_abs, ec)) {
        return fs::canonical(g_active_audit_repo_abs, ec);
    }

    if (!fs::exists(ws, ec) || !fs::is_directory(ws, ec)) return ws;

    // If workspace itself is a project root (CMakeLists.txt, pom.xml, package.json, Cargo.toml, .git, src/)
    if (fs::exists(ws / ".git", ec) || fs::exists(ws / "CMakeLists.txt", ec) ||
        fs::exists(ws / "pom.xml", ec) || fs::exists(ws / "package.json", ec) ||
        fs::exists(ws / "Cargo.toml", ec) || fs::exists(ws / "pyproject.toml", ec) || fs::exists(ws / "src", ec)) {
        return fs::canonical(ws, ec);
    }
    if (subdirs.size() == 1) {
        return fs::canonical(subdirs[0], ec);
    }
    for (const auto& sd : subdirs) {
        if (fs::exists(sd / ".git", ec) || fs::exists(sd / "CMakeLists.txt", ec) || fs::exists(sd / "pom.xml", ec) ||
            fs::exists(sd / "build.gradle", ec) || fs::exists(sd / "package.json", ec) || fs::exists(sd / "src", ec)) {
            return fs::canonical(sd, ec);
        }
    }
    return fs::canonical(ws, ec);
}

// Resolve a candidate relative or repo-prefixed path inside repo_root (stripping leading repo root or folder name if duplicated)
bool resolve_file_in_repo(const fs::path& repo_root, const std::string& raw_file, fs::path& out_abs, std::string& out_repo_rel) {
    std::error_code ec;
    std::string cleaned = trim_ws(raw_file);
    for (char& c : cleaned) if (c == '\\') c = '/';
    while (cleaned.rfind("./", 0) == 0) cleaned.erase(0, 2);
    if (cleaned.empty()) return false;

    // Strip full external repo_root prefix case-insensitively (e.g. "D:/repos/app/config/config.yaml" -> "config/config.yaml")
    std::string root_gen = repo_root.generic_string();
    while (!root_gen.empty() && root_gen.back() == '/') root_gen.pop_back();
    if (!root_gen.empty() && to_lower_ascii(cleaned).rfind(to_lower_ascii(root_gen) + "/", 0) == 0) {
        cleaned.erase(0, root_gen.size() + 1);
    }

    std::string repo_folder = repo_root.filename().string();
    if (!repo_folder.empty() && to_lower_ascii(cleaned).rfind(to_lower_ascii(repo_folder) + "/", 0) == 0) {
        cleaned.erase(0, repo_folder.size() + 1);
    }

    if (is_benchmark_artifact_filename(fs::path(cleaned).filename().string())) {
        return false;
    }

    fs::path cand = repo_root / cleaned;
    if (fs::exists(cand, ec) && fs::is_regular_file(cand, ec)) {
        fs::path canon = fs::canonical(cand, ec);
        fs::path root_canon = fs::canonical(repo_root, ec);
        if (!ec && canon.generic_string().find(root_canon.generic_string()) == 0) {
            out_abs = canon;
            out_repo_rel = fs::relative(canon, root_canon, ec).generic_string();
            return true;
        }
    }

    // Fallback: if unique filename inside repo_root (excluding test/demo if main exists)
    std::string target_fname = fs::path(cleaned).filename().string();
    if (target_fname.empty()) return false;
    std::vector<fs::path> main_hits, other_hits;
    fs::recursive_directory_iterator it(repo_root, fs::directory_options::skip_permission_denied, ec), end_it;
    for (; it != end_it; it.increment(ec)) {
        if (ec) { ec.clear(); continue; }
        std::string dn = it->path().filename().string();
        if (it->is_directory(ec)) {
            if (dn == ".git" || dn == "node_modules" || dn == "target" || dn == "build" || dn == "__pycache__") {
                it.disable_recursion_pending();
            }
            continue;
        }
        if (dn == target_fname && !is_benchmark_artifact_filename(dn)) {
            std::string rel_g = fs::relative(it->path(), repo_root, ec).generic_string();
            if (rel_g.find("demo") == std::string::npos && rel_g.find("test/") == std::string::npos) {
                main_hits.push_back(it->path());
            } else {
                other_hits.push_back(it->path());
            }
        }
    }
    const auto& chosen = !main_hits.empty() ? main_hits : other_hits;
    if (chosen.size() == 1) {
        out_abs = fs::canonical(chosen[0], ec);
        out_repo_rel = fs::relative(out_abs, repo_root, ec).generic_string();
        return !ec;
    }
    return false;
}

std::string get_git_head_sha(const fs::path& repo_root, bool* out_git_present = nullptr, bool* out_historical_checkout = nullptr) {
    if (out_git_present) *out_git_present = false;
    if (out_historical_checkout) *out_historical_checkout = false;
    int ec_num = -1;
    std::string sha = trim_ws(run_process_capture("git rev-parse HEAD", repo_root.string(), 5000, 256, &ec_num));
    if (ec_num != 0 || sha.size() < 7) return "";
    for (char c : sha) {
        if (!std::isxdigit((unsigned char)c)) return "";
    }
    if (out_git_present) *out_git_present = true;

    if (out_historical_checkout) {
        // Automatic anti-leakage rule:
        // If HEAD is detached OR any local branch/tag points to commits strictly ahead of HEAD (e.g. git checkout v2.25.5 when v2.25.6 exists),
        // restrict git log forensics to HEAD's ancestry so future security-fix commits never leak into a historical audit!
        int sym_ec = -1;
        run_process_capture("git symbolic-ref -q HEAD", repo_root.string(), 3000, 256, &sym_ec);
        std::string ahead = trim_ws(run_process_capture("git log HEAD.. --oneline -n 3", repo_root.string(), 4000, 1024, nullptr));
        // `git rev-list HEAD --not --all` doesn't check descendants; check `git log --all --not HEAD --oneline -n 3`!
        std::string desc = trim_ws(run_process_capture("git log --all --not HEAD --oneline -n 5", repo_root.string(), 4000, 1024, nullptr));
        if (sym_ec != 0 && !desc.empty()) {
            *out_historical_checkout = true;
        }
        (void)ahead;
    }
    return sha;
}

// Pure C++ indentation-aware YAML leaf key extractor + Helm template key matcher
struct YamlLeafEntry {
    std::string key_path;
    std::string value;
    int line_no = 1;
};

std::vector<YamlLeafEntry> extract_yaml_leaf_keys(const fs::path& yaml_file) {
    std::vector<YamlLeafEntry> result;
    std::vector<std::string> lines;
    if (!read_all_lines_utf8(yaml_file, lines)) return result;

    struct StackItem { int indent; std::string key; };
    std::vector<StackItem> stack;

    for (size_t idx = 0; idx < lines.size(); ++idx) {
        const std::string& raw = lines[idx];
        size_t first = raw.find_first_not_of(' ');
        if (first == std::string::npos) continue;
        if (raw[first] == '#' || raw[first] == '-') continue;

        // Strip inline comment (outside quotes)
        std::string clean;
        bool in_sq = false, in_dq = false;
        for (size_t i = first; i < raw.size(); ++i) {
            char c = raw[i];
            if (c == '\'' && !in_dq) in_sq = !in_sq;
            else if (c == '"' && !in_sq) in_dq = !in_dq;
            else if (c == '#' && !in_sq && !in_dq && (i == first || raw[i - 1] == ' ')) break;
            clean.push_back(c);
        }
        clean = trim_ws(clean);
        size_t colon = clean.find(':');
        if (colon == std::string::npos || colon == 0) continue;

        std::string key = trim_ws(clean.substr(0, colon));
        // Validate key characters
        bool valid_key = !key.empty();
        for (char c : key) {
            if (!(std::isalnum((unsigned char)c) || c == '_' || c == '-' || c == '.')) {
                valid_key = false;
                break;
            }
        }
        if (!valid_key) continue;

        int indent = (int)first;
        while (!stack.empty() && stack.back().indent >= indent) {
            stack.pop_back();
        }

        std::string val = trim_ws(clean.substr(colon + 1));
        // Look ahead to see if next non-empty non-comment line is more indented (meaning this is a parent map)
        bool has_child_map = false;
        for (size_t k = idx + 1; k < lines.size(); ++k) {
            size_t nf = lines[k].find_first_not_of(' ');
            if (nf == std::string::npos || lines[k][nf] == '#') continue;
            if ((int)nf > indent && lines[k][nf] != '-') {
                has_child_map = true;
            }
            break;
        }

        stack.push_back({indent, key});
        if (!has_child_map) {
            std::string full_path;
            for (size_t si = 0; si < stack.size(); ++si) {
                if (si > 0) full_path.push_back('.');
                full_path += stack[si].key;
            }
            result.push_back({full_path, val, (int)(idx + 1)});
        }
    }
    return result;
}

std::vector<Pass0ConfigDriftItem> compute_config_vs_helm_drift(const fs::path& repo_root) {
    std::vector<Pass0ConfigDriftItem> drift;
    std::error_code ec;

    // Locate primary app config YAML
    std::vector<fs::path> app_configs;
    const std::vector<std::string> candidates = {
        "config/config.yaml", "config/config.yml",
        "src/main/resources/application.yaml", "src/main/resources/application.yml",
        "config.yaml", "application.yml"
    };
    for (const auto& rel : candidates) {
        if (fs::exists(repo_root / rel, ec) && fs::is_regular_file(repo_root / rel, ec)) {
            app_configs.push_back(repo_root / rel);
            break;
        }
    }
    if (app_configs.empty()) return drift;

    // Locate Helm templates directory
    std::vector<fs::path> helm_template_files;
    for (const std::string& hdir : {"helm", "charts", "deploy/helm", "k8s/helm"}) {
        fs::path hp = repo_root / hdir;
        if (!fs::exists(hp, ec) || !fs::is_directory(hp, ec)) continue;
        fs::recursive_directory_iterator it(hp, fs::directory_options::skip_permission_denied, ec), end_it;
        for (; it != end_it; it.increment(ec)) {
            if (ec) { ec.clear(); continue; }
            if (!it->is_regular_file(ec)) continue;
            std::string pstr = it->path().generic_string();
            if (pstr.find("/templates/") != std::string::npos) {
                std::string ext = to_lower_ascii(it->path().extension().string());
                if (ext == ".yaml" || ext == ".yml" || ext == ".tpl") {
                    helm_template_files.push_back(it->path());
                }
            }
        }
    }
    if (helm_template_files.empty()) return drift;

    // Collect all text & .Values references & leaf identifiers inside Helm templates
    std::string combined_templates;
    std::unordered_set<std::string> template_leaf_keys;
    std::unordered_set<std::string> template_dotted_paths;
    static const std::regex re_values(R"(\.Values\.([A-Za-z0-9_.\-]+))");
    static const std::regex re_yaml_key(R"((?:^|\n)\s*([A-Za-z0-9_\-]+)\s*:)");

    for (const auto& tf : helm_template_files) {
        std::ifstream in(tf, std::ios::binary);
        std::string txt((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        combined_templates += "\n" + txt;
        for (std::sregex_iterator it(txt.begin(), txt.end(), re_values), end_it; it != end_it; ++it) {
            template_dotted_paths.insert((*it)[1].str());
        }
        for (std::sregex_iterator it(txt.begin(), txt.end(), re_yaml_key), end_it; it != end_it; ++it) {
            template_leaf_keys.insert((*it)[1].str());
        }
    }

    auto app_leaves = extract_yaml_leaf_keys(app_configs[0]);
    std::string cfg_rel = fs::relative(app_configs[0], repo_root, ec).generic_string();

    for (const auto& item : app_leaves) {
        size_t last_dot = item.key_path.rfind('.');
        std::string leaf_name = (last_dot != std::string::npos) ? item.key_path.substr(last_dot + 1) : item.key_path;
        if (template_dotted_paths.count(item.key_path) > 0) continue;
        if (template_leaf_keys.count(leaf_name) > 0 && combined_templates.find(leaf_name + ":") != std::string::npos) continue;

        // Prioritize security/reliability-relevant keys or top-level feature sections so output is high-signal
        std::string low_k = to_lower_ascii(item.key_path);
        bool security_relevant =
            low_k.find("maxrequest") != std::string::npos ||
            low_k.find("size") != std::string::npos ||
            low_k.find("limit") != std::string::npos ||
            low_k.find("timeout") != std::string::npos ||
            low_k.find("reject") != std::string::npos ||
            low_k.find("enforce") != std::string::npos ||
            low_k.find("origin") != std::string::npos ||
            low_k.find("cors") != std::string::npos ||
            low_k.find("auth") != std::string::npos ||
            low_k.find("token") != std::string::npos ||
            low_k.find("tls") != std::string::npos ||
            low_k.find("ssl") != std::string::npos ||
            low_k.find("trust") != std::string::npos ||
            low_k.find("allow") != std::string::npos ||
            low_k.find("secure") != std::string::npos ||
            low_k.find("protect") != std::string::npos ||
            low_k.find("webdav") != std::string::npos ||
            low_k.find("mcp") != std::string::npos ||
            low_k.find("cookie") != std::string::npos ||
            low_k.find("session") != std::string::npos ||
            low_k.find("depth") != std::string::npos ||
            low_k.find("openapi") != std::string::npos;

        if (security_relevant) {
            Pass0ConfigDriftItem di;
            di.key_path = item.key_path;
            di.config_value = item.value.empty() ? "(empty/null)" : item.value;
            di.config_file = cfg_rel + ":" + std::to_string(item.line_no);
            di.note = "Present in app config (" + di.config_file + ", default=" + di.config_value + "), OMITTED from Helm templates/";
            drift.push_back(std::move(di));
        }
    }
    return drift;
}

const std::string& get_bff_token_service_checklist_md() {
    static const std::string kChecklist =
        "### Auto-Activated Domain Profile: OAuth2 BFF & Federation Token-Service Security Checklist\n"
        "1. **RFC 8693 / On-Behalf-Of (OBO) Token Exchange & Confused Deputy:**\n"
        "   - Verify inbound subject/actor token `aud` AND `azp`/`client_id` are strictly validated BEFORE minting or exchanging downstream tokens (preventing a token issued for Service X from pivoting to Service Y).\n"
        "   - Verify requested `scope` / `audience` is strictly downscoped against caller entitlement mappings (no privilege escalation across tenants/audiences).\n"
        "   - Verify JWS `alg` is pinned (`RS256`/`ES256`), explicitly rejecting `alg: none` and RSA-public-key HMAC confusion (`HS256`).\n"
        "2. **BFF Browser Session <-> Upstream Bearer Token Bridge:**\n"
        "   - Check session cookie attributes (`__Host-` prefix, `Secure`, `HttpOnly`, `SameSite=Lax` or `Strict`).\n"
        "   - Verify CSRF protection on ALL state-changing cookie-authenticated BFF routes (including `application/json` and `multipart/form-data` endpoints, not just form posts).\n"
        "   - Verify the BFF **strips browser session cookies (`Cookie` header)** before proxying requests with upstream `Authorization: Bearer` tokens to backend microservices.\n"
        "   - Check back-channel / RP-initiated logout invalidates server-side token store entries and that session TTL <= underlying refresh/access token lifetime.\n"
        "3. **OIDC Login, PKCE & Redirect Flows:**\n"
        "   - Verify exact `redirect_uri` & `post_logout_redirect_uri` validation and neutralize open-redirect parameters (`return_to`, `continue`, `RelayState`, `target`, protocol-relative `//evil` or `\\evil`).\n"
        "   - Verify `state`, `nonce`, and PKCE `code_verifier` are cryptographically bound to the initiating browser session cookie (preventing login CSRF & authorization-code injection).\n";
    return kChecklist;
}

} // anonymous namespace

// ════════════════════════════════════════════════════════════════════════════════
//  Active Audit Session & Blind-Benchmark Exclusion Guard
// ════════════════════════════════════════════════════════════════════════════════

void set_active_audit_session(const std::string& session_id, const std::string& repo_root_abs) {
    std::lock_guard<std::mutex> lock(g_audit_mutex);
    g_active_audit_session_id = sanitize_session_id(session_id);
    if (!repo_root_abs.empty()) {
        g_active_audit_repo_abs = repo_root_abs;
    }
}

std::string get_active_audit_session_id() {
    std::lock_guard<std::mutex> lock(g_audit_mutex);
    return g_active_audit_session_id;
}

std::string get_active_audit_repo_abs() {
    std::lock_guard<std::mutex> lock(g_audit_mutex);
    return g_active_audit_repo_abs;
}

bool is_blind_excluded_audit_path(const std::string& raw_or_abs_path) {
    if (raw_or_abs_path.empty()) return false;
    std::string fname = fs::path(raw_or_abs_path).filename().string();
    return is_benchmark_artifact_filename(fname);
}

// ════════════════════════════════════════════════════════════════════════════════
//  Upgrade 1: Engine-Owned record_finding() & record_ruled_out() Tools
// ════════════════════════════════════════════════════════════════════════════════

json get_Canonical_record_finding_schema() {
    return {
        {"type", "function"},
        {"function", {
            {"name", "record_finding"},
            {"description", "Persist a confirmed security vulnerability or Git history OPSEC leak immediately upon verification. The C++ engine validates file existence and line bounds and slices exact verbatim source lines directly from disk into findings_ledger.jsonl (guaranteeing 0% hallucinated code quotes across KV compactions)."},
            {"parameters", {
                {"type", "object"},
                {"properties", {
                    {"file", {{"type", "string"}, {"description", "Relative path to the affected file (e.g. src/main/java/.../ApiGateway.java)"}}},
                    {"start_line", {{"type", "integer"}, {"description", "1-based start line of the vulnerable code block"}}},
                    {"end_line", {{"type", "integer"}, {"description", "1-based inclusive end line of the vulnerable code block"}}},
                    {"additional_locations", {
                        {"type", "array"},
                        {"description", "Optional secondary code locations involved in the same root-cause finding"},
                        {"items", {
                            {"type", "object"},
                            {"properties", {
                                {"file", {{"type", "string"}}},
                                {"start_line", {{"type", "integer"}}},
                                {"end_line", {{"type", "integer"}}}
                            }},
                            {"required", json::array({"file", "start_line", "end_line"})}
                        }}
                    }},
                    {"git_commit_sha", {{"type", "string"}, {"description", "Optional commit SHA ONLY when recording a historical secret/infra leak scrubbed from HEAD"}}},
                    {"severity", {{"type", "string"}, {"enum", json::array({"Critical", "High", "Medium", "Low", "Info"})}}},
                    {"title", {{"type", "string"}, {"description", "Concise technical vulnerability title"}}},
                    {"cwe", {{"type", "string"}, {"description", "Optional CWE identifier (e.g. CWE-347)"}}},
                    {"applicability", {{"type", "string"}, {"description", "Exact config flag, listener, or deployment condition required for exploitability"}}},
                    {"caller_trace", {{"type", "string"}, {"description", "Grep caller trace proving reachability from a live network entrypoint (or commit SHA for Git history leaks)"}}},
                    {"attack_mechanics", {{"type", "string"}, {"description", "Numbered step-by-step exploit flow referencing exact real method and variable names"}}},
                    {"remediation", {{"type", "string"}, {"description", "Minimal, backward-compatible code or configuration fix"}}}
                }},
                {"required", json::array({"file", "start_line", "end_line", "severity", "title", "applicability", "caller_trace", "attack_mechanics", "remediation"})}
            }}
        }}
    };
}

json get_Canonical_record_ruled_out_schema() {
    return {
        {"type", "function"},
        {"function", {
            {"name", "record_ruled_out"},
            {"description", "Persist a verified non-issue, dead-code helper (0 callers), or already-mitigated control into ruled_out_ledger.jsonl so it is documented as checked and never misreported."},
            {"parameters", {
                {"type", "object"},
                {"properties", {
                    {"area", {{"type", "string"}, {"description", "Security area or hypothesis checked (e.g. SSRF URI validation, Admin auth allowlist, API key hashing)"}}},
                    {"file", {{"type", "string"}, {"description", "Relative path to the inspected file"}}},
                    {"start_line", {{"type", "integer"}}},
                    {"end_line", {{"type", "integer"}}},
                    {"reason", {{"type", "string"}, {"description", "Concrete code/caller evidence proving why this is safe or unreachable"}}}
                }},
                {"required", json::array({"area", "file", "reason"})}
            }}
        }}
    };
}

std::vector<std::string> suggest_closest_repo_files(
    const std::string& missing_name,
    const std::string& repo_root_abs,
    size_t max_suggestions)
{
    std::vector<std::string> out;
    std::error_code ec;
    fs::path root(repo_root_abs);
    if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) return out;

    std::string target_stem = to_lower_ascii(fs::path(missing_name).stem().string());
    if (target_stem.empty()) target_stem = to_lower_ascii(missing_name);

    struct ScoredPath { double score; std::string rel; };
    std::vector<ScoredPath> scored;

    fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec), end_it;
    for (; it != end_it; it.increment(ec)) {
        if (ec) { ec.clear(); continue; }
        std::string dn = it->path().filename().string();
        if (it->is_directory(ec)) {
            if (dn == ".git" || dn == "node_modules" || dn == "target" || dn == "build" || dn == "__pycache__") {
                it.disable_recursion_pending();
            }
            continue;
        }
        if (is_benchmark_artifact_filename(dn)) continue;
        std::string stem = to_lower_ascii(it->path().stem().string());
        if (stem.empty()) continue;

        size_t dist = edit_distance_ci(target_stem, stem);
        size_t max_len = std::max(target_stem.size(), stem.size());
        double sim = 1.0 - ((double)dist / (double)std::max<size_t>(1, max_len));
        if (stem.find(target_stem.substr(0, std::min<size_t>(4, target_stem.size()))) != std::string::npos) {
            sim += 0.25;
        }
        if (sim >= 0.38) {
            scored.push_back({sim, fs::relative(it->path(), root, ec).generic_string()});
        }
    }
    std::sort(scored.begin(), scored.end(), [](const ScoredPath& a, const ScoredPath& b) {
        return a.score > b.score;
    });
    for (size_t i = 0; i < std::min(max_suggestions, scored.size()); ++i) {
        out.push_back(scored[i].rel);
    }
    return out;
}

std::string record_finding_tool(const json& args, const std::string& session_id, const std::string& current_slice) {
    std::lock_guard<std::mutex> lock(g_audit_mutex);
    std::string sid = sanitize_session_id(session_id.empty() ? g_active_audit_session_id : session_id);
    fs::path audit_dir = get_audit_session_dir(sid);
    fs::path repo_root = resolve_audit_repo_root_unlocked(sid);

    std::string raw_file = args.value("file", "");
    int start_line = args.value("start_line", 0);
    int end_line = args.value("end_line", 0);
    std::string git_sha = trim_ws(args.value("git_commit_sha", ""));
    std::string title = trim_ws(args.value("title", ""));
    std::string caller_trace = trim_ws(args.value("caller_trace", ""));

    if (raw_file.empty() || title.empty()) {
        return "[Error: record_finding requires non-empty 'file' and 'title'.]";
    }
    if (is_blind_excluded_audit_path(raw_file)) {
        return "[Error: File '" + raw_file + "' is outside target repository audit scope.]";
    }

    // Auto-route self-declared non-vulnerabilities / synthetic placeholders (e.g. "not a real leak", "attack_mechanics": "n/a")
    // directly into ruled_out_ledger.jsonl instead of polluting the Findings table with an [Info] non-issue!
    {
        std::string sev_check = normalize_severity(args.value("severity", "Medium"));
        std::string low_ta = to_lower_ascii(title + " " + args.value("applicability", ""));
        std::string low_mech = to_lower_ascii(trim_ws(args.value("attack_mechanics", "")));
        std::string low_rem = to_lower_ascii(trim_ws(args.value("remediation", "")));
        bool self_declared_non_issue =
            low_ta.find("not a real leak") != std::string::npos ||
            low_ta.find("not a leak") != std::string::npos ||
            low_ta.find("not a vulnerability") != std::string::npos ||
            low_ta.find("not vulnerable") != std::string::npos ||
            low_ta.find("canonical example") != std::string::npos ||
            ((sev_check == "Info" || sev_check == "Low") &&
             (low_mech == "n/a" || low_mech == "none" || low_mech == "not applicable") &&
             (low_rem == "n/a" || low_rem.rfind("none", 0) == 0));
        if (self_declared_non_issue) {
            fs::path ro_abs;
            std::string ro_rel;
            bool ro_ok = resolve_file_in_repo(repo_root, raw_file, ro_abs, ro_rel);
            AuditRuledOutRecord ro;
            ro.area = title;
            ro.file = ro_ok ? ro_rel : trim_ws(raw_file);
            ro.start_line = std::max(0, start_line);
            ro.end_line = std::max(ro.start_line, end_line);
            std::string app_s = trim_ws(args.value("applicability", ""));
            ro.reason = !app_s.empty() ? app_s : title;
            ro.source = "agent";
            append_ruled_out_unlocked(audit_dir, ro);
            return "[Auto-routed non-vulnerability '" + title + "' to ruled_out_ledger.jsonl (Verified Safe Controls & Ruled-Out Hypotheses).]";
        }
    }

    // Deterministic C++ git_commit_sha Auto-Resolver:
    // If the LLM describes a historical Git commit leak (.git / git history / leaked in git) in title/mechanics
    // but omits the optional "git_commit_sha" parameter, resolve the exact commit SHA from pass0_recon.json!
    if (git_sha.empty()) {
        std::string full_probe = title + " " + args.value("attack_mechanics", "") + " " + caller_trace + " " + args.value("applicability", "");
        std::string low_probe = to_lower_ascii(full_probe);
        bool mentions_git_history =
            low_probe.find("git history") != std::string::npos ||
            low_probe.find("in .git") != std::string::npos ||
            low_probe.find("from .git") != std::string::npos ||
            low_probe.find("exposed in .git") != std::string::npos ||
            low_probe.find("committed in git") != std::string::npos ||
            low_probe.find("committed to git") != std::string::npos ||
            low_probe.find("leaked in git") != std::string::npos ||
            low_probe.find("in git commit") != std::string::npos ||
            low_probe.find("historical commit") != std::string::npos ||
            low_probe.find("historical git") != std::string::npos ||
            low_probe.find("commit history") != std::string::npos;

        if (mentions_git_history) {
            std::error_code p0_ec;
            fs::path p0_path = audit_dir / "pass0_recon.json";
            if (fs::exists(p0_path, p0_ec)) {
                try {
                    std::ifstream p0_in(p0_path, std::ios::binary);
                    json pj = json::parse(p0_in);
                    if (pj.contains("git_hits") && pj["git_hits"].is_array()) {
                        static const std::unordered_set<std::string> kGitStop = {
                            "plaintext", "password", "passwords", "secret", "secrets", "keystore", "truststore",
                            "committed", "commit", "commits", "history", "historical", "permanently", "exposed",
                            "leaked", "config", "internal", "endpoint", "endpoints", "prefix", "tenant", "service",
                            "services", "repository", "string", "value", "values", "default", "defaults", "private",
                            "public", "certificate", "token", "tokens", "credential", "credentials", "anyone",
                            "access", "cloning", "clone", "removed", "deleted", "scrubbed", "clear", "cleartext"
                        };
                        std::vector<std::string> dist_toks;
                        std::unordered_set<std::string> seen_dt;
                        std::string cur_t;
                        for (char c : low_probe) {
                            if (std::isalnum((unsigned char)c) || c == '-' || c == '_') cur_t.push_back(c);
                            else {
                                while (!cur_t.empty() && (cur_t.front() == '-' || cur_t.front() == '_')) cur_t.erase(0, 1);
                                while (!cur_t.empty() && (cur_t.back() == '-' || cur_t.back() == '_')) cur_t.pop_back();
                                if (cur_t.size() >= 5 && !kGitStop.count(cur_t) && seen_dt.insert(cur_t).second) {
                                    dist_toks.push_back(cur_t);
                                }
                                cur_t.clear();
                            }
                        }
                        while (!cur_t.empty() && (cur_t.front() == '-' || cur_t.front() == '_')) cur_t.erase(0, 1);
                        while (!cur_t.empty() && (cur_t.back() == '-' || cur_t.back() == '_')) cur_t.pop_back();
                        if (cur_t.size() >= 5 && !kGitStop.count(cur_t) && seen_dt.insert(cur_t).second) {
                            dist_toks.push_back(cur_t);
                        }

                        std::string best_sha;
                        int best_score = 0;
                        for (const auto& gh : pj["git_hits"]) {
                            std::string g_sha = to_lower_ascii(gh.value("sha", ""));
                            std::string g_det = to_lower_ascii(gh.value("detail", ""));
                            std::string g_sub = to_lower_ascii(gh.value("subject", ""));
                            if (g_sha.size() < 7) continue;

                            int sc = 0;
                            if (low_probe.find(g_sha) != std::string::npos) {
                                sc += 20;
                            }
                            for (const auto& tk : dist_toks) {
                                if (tk == g_sha) continue;
                                size_t dpos = g_det.find(tk);
                                if (dpos != std::string::npos) {
                                    // Check if this segment in g_det ("file: + ..." vs "file: - ...") is an addition!
                                    size_t seg_start = g_det.rfind('|', dpos);
                                    seg_start = (seg_start == std::string::npos) ? 0 : (seg_start + 1);
                                    std::string seg = g_det.substr(seg_start, dpos - seg_start);
                                    bool is_addition = (seg.find(": +") != std::string::npos);
                                    int base_pts = (tk.size() >= 12) ? 25 : 10;
                                    sc += is_addition ? (base_pts + 6) : base_pts;
                                } else if (g_sub.find(tk) != std::string::npos) {
                                    sc += 4;
                                }
                            }
                            if (sc > best_score) {
                                best_score = sc;
                                best_sha = gh.value("sha", "");
                            }
                        }
                        if (best_score >= 10 && !best_sha.empty()) {
                            git_sha = best_sha;
                        }
                    }
                } catch (...) {}
            }
        }
    }

    if (caller_trace.size() < 4 && git_sha.empty()) {
        std::string low_rf = to_lower_ascii(raw_file);
        bool is_cfg_or_manifest =
            low_rf.find(".yaml") != std::string::npos ||
            low_rf.find(".yml") != std::string::npos ||
            low_rf.find(".properties") != std::string::npos ||
            low_rf.find(".json") != std::string::npos ||
            low_rf.find(".xml") != std::string::npos ||
            low_rf.find(".toml") != std::string::npos ||
            low_rf.find(".cmake") != std::string::npos ||
            low_rf.find("cmakelists.txt") != std::string::npos ||
            low_rf.find(".ps1") != std::string::npos ||
            low_rf.find(".sh") != std::string::npos ||
            low_rf.find(".bat") != std::string::npos ||
            low_rf.find(".iss") != std::string::npos ||
            low_rf.find(".gitignore") != std::string::npos ||
            low_rf.find("dockerfile") != std::string::npos;
        if (is_cfg_or_manifest) {
            caller_trace = "Build / installer / runtime configuration manifest";
        } else {
            return "[Error: 'caller_trace' cannot be empty. Run grep across production source files (e.g. src/ or web/) to verify live callers before calling record_finding.]";
        }
    }

    std::string head_sha = get_git_head_sha(repo_root);
    std::string canonical_rel;
    std::string verbatim_slice;

    if (!git_sha.empty()) {
        // Validate hex commit SHA for historical git leak findings
        for (char c : git_sha) {
            if (!std::isxdigit((unsigned char)c)) {
                return "[Error: Invalid git_commit_sha '" + git_sha + "' — must be a hexadecimal commit hash.]";
            }
        }
        canonical_rel = trim_ws(raw_file);
        for (char& c : canonical_rel) if (c == '\\') c = '/';
        while (canonical_rel.rfind("./", 0) == 0) canonical_rel.erase(0, 2);
        std::string root_gen = repo_root.generic_string();
        while (!root_gen.empty() && root_gen.back() == '/') root_gen.pop_back();
        if (!root_gen.empty() && to_lower_ascii(canonical_rel).rfind(to_lower_ascii(root_gen) + "/", 0) == 0) {
            canonical_rel.erase(0, root_gen.size() + 1);
        }
        std::string repo_folder = repo_root.filename().string();
        if (!repo_folder.empty() && to_lower_ascii(canonical_rel).rfind(to_lower_ascii(repo_folder) + "/", 0) == 0) {
            canonical_rel.erase(0, repo_folder.size() + 1);
        }

        int git_ec = -1;
        std::string diff_out = run_process_capture(
            "git show --no-color --oneline -U3 " + git_sha + " -- \"" + canonical_rel + "\"",
            repo_root.string(), 8000, 24000, &git_ec);
        // Note: when git_sha exists but did NOT touch canonical_rel, `git show <sha> -- <file>` exits 0 with ONLY the 1-line commit subject (no "@@" diff hunk)!
        if (git_ec != 0 || diff_out.find("@@") == std::string::npos) {
            std::string full_commit_diff = run_process_capture(
                "git show --no-color --oneline -U3 " + git_sha + " -- . \":(exclude)src/embedded_web.hpp\" \":(exclude)Articles\" \":(exclude)benchmarks\"",
                repo_root.string(), 8000, 24000, &git_ec);
            if (git_ec != 0 || full_commit_diff.find("@@") == std::string::npos) {
                full_commit_diff = run_process_capture(
                    "git show --no-color --oneline -U3 " + git_sha,
                    repo_root.string(), 8000, 24000, &git_ec);
            }
            if (git_ec != 0 || trim_ws(full_commit_diff).empty()) {
                return "[Error: Commit SHA '" + git_sha + "' not found in repository Git history.]";
            }
            diff_out = full_commit_diff;

            // Auto-correct canonical_rel & start_line/end_line to the file actually modified in git_sha!
            std::istringstream fds(diff_out);
            std::string dl, first_file, matched_file;
            int first_hunk_ln = 0, matched_hunk_ln = 0, cur_hunk_ln = 0;
            std::string cur_file;
            std::string low_desc_probe = to_lower_ascii(title + " " + args.value("attack_mechanics", ""));
            while (std::getline(fds, dl)) {
                if (!dl.empty() && dl.back() == '\r') dl.pop_back();
                if (dl.rfind("+++ b/", 0) == 0) {
                    cur_file = trim_ws(dl.substr(6));
                    if (first_file.empty() && !cur_file.empty()) first_file = cur_file;
                } else if (dl.rfind("@@ ", 0) == 0) {
                    size_t plus_p = dl.find('+');
                    if (plus_p != std::string::npos) {
                        cur_hunk_ln = std::atoi(dl.c_str() + plus_p + 1);
                        if (first_hunk_ln == 0 && cur_hunk_ln > 0) first_hunk_ln = cur_hunk_ln;
                    }
                } else if ((dl.rfind("+", 0) == 0 || dl.rfind("-", 0) == 0) && dl.rfind("+++", 0) != 0 && dl.rfind("---", 0) != 0) {
                    std::string low_dl = to_lower_ascii(dl);
                    if (matched_file.empty() && !cur_file.empty() &&
                        ((low_desc_probe.find("vpce-") != std::string::npos && low_dl.find("vpce-") != std::string::npos) ||
                         (low_desc_probe.find("password") != std::string::npos && low_dl.find("password") != std::string::npos) ||
                         (low_desc_probe.find("secret") != std::string::npos && low_dl.find("secret") != std::string::npos) ||
                         (low_desc_probe.find("truststore") != std::string::npos && low_dl.find("truststore") != std::string::npos) ||
                         (low_desc_probe.find("keystore") != std::string::npos && low_dl.find("keystore") != std::string::npos))) {
                        matched_file = cur_file;
                        matched_hunk_ln = cur_hunk_ln;
                    }
                }
            }
            std::string chosen_file = !matched_file.empty() ? matched_file : first_file;
            int chosen_ln = !matched_file.empty() ? matched_hunk_ln : first_hunk_ln;
            if (!chosen_file.empty()) {
                canonical_rel = chosen_file;
                if (chosen_ln > 0) {
                    start_line = chosen_ln;
                    end_line = chosen_ln + 6;
                }
                int scoped_ec = -1;
                std::string scoped_diff = run_process_capture(
                    "git show --no-color --oneline -U3 " + git_sha + " -- \"" + canonical_rel + "\"",
                    repo_root.string(), 8000, 24000, &scoped_ec);
                if (scoped_ec == 0 && scoped_diff.find("@@") != std::string::npos) {
                    diff_out = scoped_diff;
                }
            }
        }
        if (diff_out.size() > 4800 && start_line > 1) {
            int blob_ec = -1;
            std::string blob_out = run_process_capture(
                "git show --no-color " + git_sha + ":\"" + canonical_rel + "\"",
                repo_root.string(), 8000, 65536, &blob_ec);
            if (blob_ec == 0 && !blob_out.empty()) {
                std::istringstream bss(blob_out);
                std::vector<std::string> blines;
                std::string bl;
                while (std::getline(bss, bl)) {
                    if (!bl.empty() && bl.back() == '\r') bl.pop_back();
                    blines.push_back(std::move(bl));
                }
                if (!blines.empty() && start_line <= (int)blines.size()) {
                    int bs = std::max(1, start_line - 4);
                    int be = std::min((int)blines.size(), std::max(bs, end_line) + 4);
                    std::ostringstream slice_ss;
                    slice_ss << "commit " << git_sha << " (" << canonical_rel << "):\n";
                    for (int ln = bs; ln <= be; ++ln) {
                        slice_ss << ln << ": " << blines[ln - 1] << "\n";
                    }
                    diff_out = slice_ss.str();
                }
            }
        }
        if (diff_out.size() > 4800) diff_out = diff_out.substr(0, 4800) + "\n... [commit diff excerpt truncated]";
        verbatim_slice = trim_ws(diff_out);
        if (caller_trace.empty()) {
            caller_trace = "Git commit history (" + git_sha + ") accessible to anyone cloning the repository";
        }
        if (start_line < 1) start_line = 1;
        if (end_line < start_line) end_line = start_line;
    } else {
        fs::path file_abs;
        if (!resolve_file_in_repo(repo_root, raw_file, file_abs, canonical_rel)) {
            auto suggestions = suggest_closest_repo_files(raw_file, repo_root.string(), 5);
            std::string hint;
            if (!suggestions.empty()) {
                hint = " Closest real files in repository: ";
                for (size_t i = 0; i < suggestions.size(); ++i) {
                    if (i > 0) hint += ", ";
                    hint += "'" + suggestions[i] + "'";
                }
                hint += ".";
            }
            return "[Error: File '" + raw_file + "' does not exist in target repository." + hint +
                   " Verify exact path with read_file or drop hallucinated finding.]";
        }

        std::vector<std::string> lines;
        if (!read_all_lines_utf8(file_abs, lines) || lines.empty()) {
            return "[Error: Could not read lines from '" + canonical_rel + "'.]";
        }
        int total_lines = (int)lines.size();
        if (start_line < 1 || end_line < start_line || end_line > total_lines) {
            return "[Error: Out-of-bounds line range " + std::to_string(start_line) + "-" + std::to_string(end_line) +
                   " for '" + canonical_rel + "' (file has " + std::to_string(total_lines) +
                   " lines). Call read_file to check exact line numbers.]";
        }
        // Cap oversized single slices to 45 lines around start_line so reports remain concise & surgical
        int capped_end = std::min(end_line, start_line + 44);

        // Primary Line-Range Relevance Verifier for source files (>= 60 lines):
        // Prevents citing an unrelated method (e.g. ApiGateway.java#L134-L144 start()/stop()) when the finding
        // actually describes handleInitialize / authorizeRequest / isOpaAllowed elsewhere in the same file!
        std::string p_ext = to_lower_ascii(file_abs.extension().string());
        bool is_primary_code = (total_lines >= 60) &&
            (p_ext == ".java" || p_ext == ".kt" || p_ext == ".ts" || p_ext == ".tsx" ||
             p_ext == ".js" || p_ext == ".py" || p_ext == ".go" || p_ext == ".cs" || p_ext == ".rs" ||
             p_ext == ".cpp" || p_ext == ".hpp" || p_ext == ".c");
        if (is_primary_code) {
            static const std::unordered_set<std::string> kPrimStop = {
                "public", "private", "protected", "static", "final", "class", "interface", "void", "return",
                "string", "boolean", "integer", "object", "throw", "throws", "catch", "super", "import",
                "package", "line", "lines", "file", "files", "method", "methods", "call", "calls", "called",
                "request", "requests", "response", "server", "client", "clients", "service", "services",
                "config", "configuration", "default", "defaults", "true", "false", "null", "http", "https",
                "port", "start", "started", "stop", "error", "when", "with", "from", "into", "that", "this",
                "only", "never", "every", "without", "check", "checked", "unchecked", "unverified", "verified",
                "raw", "straight", "feeds", "pass", "passes", "passed", "missing", "bypass", "allows", "allow",
                "gateway", "handler", "filter", "controller", "utils", "util", "store", "manager", "provider"
            };
            // Also exclude tokens derived from the file's own path/class name (e.g. "api", "apigateway", "undertow")
            std::unordered_set<std::string> self_path_toks;
            auto add_toks = [](const std::string& src_s, std::unordered_set<std::string>& dst, size_t min_l) {
                std::string cur;
                for (char c : to_lower_ascii(src_s)) {
                    if (std::isalnum((unsigned char)c)) cur.push_back(c);
                    else {
                        if (cur.size() >= min_l) dst.insert(cur);
                        cur.clear();
                    }
                }
                if (cur.size() >= min_l) dst.insert(cur);
            };
            add_toks(canonical_rel, self_path_toks, 3);
            // Split CamelCase stem too (e.g. "ApiGateway" -> "api", "gateway")
            std::string stem_raw = file_abs.stem().string();
            std::string camel_part;
            for (char c : stem_raw) {
                if (std::isupper((unsigned char)c) && !camel_part.empty()) {
                    if (camel_part.size() >= 3) self_path_toks.insert(to_lower_ascii(camel_part));
                    camel_part.clear();
                }
                if (std::isalnum((unsigned char)c)) camel_part.push_back(c);
            }
            if (camel_part.size() >= 3) self_path_toks.insert(to_lower_ascii(camel_part));

            std::unordered_set<std::string> prim_kws;
            std::string combined_desc = title + " " + caller_trace + " " + args.value("attack_mechanics", "");
            std::string cur;
            for (char c : to_lower_ascii(combined_desc)) {
                if (std::isalnum((unsigned char)c)) cur.push_back(c);
                else {
                    if (cur.size() >= 4 && !kPrimStop.count(cur) && !self_path_toks.count(cur)) prim_kws.insert(cur);
                    cur.clear();
                }
            }
            if (cur.size() >= 4 && !kPrimStop.count(cur) && !self_path_toks.count(cur)) prim_kws.insert(cur);

            // Reject primary code ranges that contain ZERO executable lines (100% comments/whitespace, e.g. RestGateway.java#L308-L316)
            int exec_lines_in_primary = 0;
            {
                bool in_blk_c = false;
                for (int ln = 1; ln <= capped_end; ++ln) {
                    std::string tln = trim_ws(lines[ln - 1]);
                    bool line_has_code = false;
                    size_t pos = 0;
                    while (pos < tln.size()) {
                        if (in_blk_c) {
                            size_t end_c = tln.find("*/", pos);
                            if (end_c == std::string::npos) { pos = tln.size(); break; }
                            in_blk_c = false;
                            pos = end_c + 2;
                        } else {
                            while (pos < tln.size() && (tln[pos] == ' ' || tln[pos] == '\t')) pos++;
                            if (pos >= tln.size()) break;
                            if (tln.compare(pos, 2, "//") == 0 || (p_ext == ".py" && tln[pos] == '#')) break;
                            if (tln.compare(pos, 2, "/*") == 0) {
                                in_blk_c = true;
                                pos += 2;
                                continue;
                            }
                            line_has_code = true;
                            size_t next_blk = tln.find("/*", pos);
                            size_t next_sl = tln.find("//", pos);
                            if (next_sl != std::string::npos && (next_blk == std::string::npos || next_sl < next_blk)) break;
                            if (next_blk != std::string::npos) { in_blk_c = true; pos = next_blk + 2; }
                            else break;
                        }
                    }
                    if (ln >= start_line && line_has_code && tln.rfind("import ", 0) != 0 && tln.rfind("package ", 0) != 0) {
                        exec_lines_in_primary++;
                    }
                }
            }

            if (!prim_kws.empty() || exec_lines_in_primary == 0) {
                int w_s = std::max(1, start_line - 6);
                int w_e = std::min(total_lines, capped_end + 6);
                std::string win_low;
                for (int ln = w_s; ln <= w_e; ++ln) win_low += to_lower_ascii(lines[ln - 1]) + "\n";

                bool win_matched = (exec_lines_in_primary > 0);
                if (win_matched && !prim_kws.empty()) {
                    win_matched = false;
                    for (const auto& kw : prim_kws) {
                        if (win_low.find(kw) != std::string::npos) { win_matched = true; break; }
                    }
                }

                if (!win_matched) {
                    // Scan entire file for lines that DO match the finding's cited methods/identifiers
                    struct HitLine { int ln; int score; std::string text; };
                    std::vector<HitLine> hits;
                    bool scan_in_blk = false;
                    for (int ln = 1; ln <= total_lines; ++ln) {
                        std::string trimmed_ln = trim_ws(lines[ln - 1]);
                        if (scan_in_blk) {
                            if (trimmed_ln.find("*/") != std::string::npos) scan_in_blk = false;
                            continue;
                        }
                        if (trimmed_ln.rfind("/*", 0) == 0) {
                            if (trimmed_ln.find("*/") == std::string::npos) scan_in_blk = true;
                            continue;
                        }
                        if (trimmed_ln.empty() || trimmed_ln.rfind("//", 0) == 0 || trimmed_ln.rfind("*", 0) == 0 || trimmed_ln.rfind("import ", 0) == 0) continue;
                        std::string ll = to_lower_ascii(trimmed_ln);
                        int sc = 0;
                        bool is_decl_line =
                            ll.find("private ") != std::string::npos ||
                            ll.find("public ") != std::string::npos ||
                            ll.find("protected ") != std::string::npos ||
                            ll.find("def ") != std::string::npos ||
                            ll.find("func ") != std::string::npos ||
                            ll.find("function ") != std::string::npos;
                        for (const auto& kw : prim_kws) {
                            if (ll.find(kw) != std::string::npos) {
                                sc += (kw.size() >= 8 ? 3 : 1);
                                if (is_decl_line && kw.size() >= 8 && ll.find(kw + "(") != std::string::npos) {
                                    sc += 5; // Surface exact method declaration start_line!
                                }
                            }
                        }
                        if (sc >= 2) {
                            hits.push_back({ln, sc, trimmed_ln.substr(0, 115)});
                        }
                    }
                    if (!hits.empty() || exec_lines_in_primary == 0) {
                        std::stable_sort(hits.begin(), hits.end(), [](const HitLine& a, const HitLine& b) {
                            return a.score > b.score;
                        });
                        std::vector<HitLine> top_hits;
                        for (const auto& h : hits) {
                            bool near_existing = false;
                            for (const auto& th : top_hits) if (std::abs(th.ln - h.ln) <= 6) near_existing = true;
                            if (!near_existing) {
                                top_hits.push_back(h);
                                if (top_hits.size() >= 6) break;
                            }
                        }
                        std::sort(top_hits.begin(), top_hits.end(), [](const HitLine& a, const HitLine& b) {
                            return a.ln < b.ln;
                        });
                        std::ostringstream hint_ss;
                        if (exec_lines_in_primary == 0) {
                            hint_ss << "[Error: Primary line range '" << canonical_rel << "#L" << start_line << "-L" << capped_end
                                    << "' contains ONLY comments/blank lines (0 executable code lines)!";
                        } else {
                            hint_ss << "[Error: Primary line range '" << canonical_rel << "#L" << start_line << "-L" << capped_end
                                    << "' does NOT contain the methods/symbols described in your finding (lines "
                                    << start_line << "-" << std::min(capped_end, start_line + 2) << " contain: \""
                                    << trim_ws(lines[start_line - 1]).substr(0, 90) << "\").";
                        }
                        if (!top_hits.empty()) {
                            hint_ss << "\nActual matching executable lines in '" << canonical_rel << "':\n";
                            for (const auto& th : top_hits) {
                                hint_ss << "  " << th.ln << ": " << th.text << "\n";
                            }
                        }
                        hint_ss << " Re-call record_finding(...) immediately using the exact executable start_line..end_line (or call record_ruled_out if mitigated)!]";
                        return hint_ss.str();
                    }
                }
            }
        }

        // Endpoint / Route-Literal Anchor Check: if title or caller_trace cites a concrete HTTP route (e.g. "/v1/mcp/servers"),
        // verify that route actually appears in 'canonical_rel'; if it lives in a different repo file (e.g. src/agentic.cpp), redirect!
        {
            static const std::regex re_route_lit(R"((?:^|[\s`'"(])(/(?:v1|v2|api)/[A-Za-z0-9_./-]{4,}))");
            std::string cite_blob = title + " " + caller_trace;
            std::string full_file_low;
            for (const auto& fl : lines) full_file_low += to_lower_ascii(fl) + "\n";

            for (std::sregex_iterator rit(cite_blob.begin(), cite_blob.end(), re_route_lit), rend; rit != rend; ++rit) {
                std::string rlit = (*rit)[1].str();
                while (!rlit.empty() && (rlit.back() == '.' || rlit.back() == ',' || rlit.back() == ')' || rlit.back() == '`')) {
                    rlit.pop_back();
                }
                if (rlit.size() < 8 || rlit.find('*') != std::string::npos) continue;
                std::string rlit_low = to_lower_ascii(rlit);
                if (full_file_low.find(rlit_low) != std::string::npos) continue;

                // Search repository for the actual file defining this route literal
                std::string grep_hits = run_process_capture(
                    "git grep -inF \"" + rlit + "\" -- src/ app/ server/ web/",
                    repo_root.string(), 4000, 2500, nullptr);
                if (trim_ws(grep_hits).empty()) {
                    grep_hits = run_process_capture(
                        "git grep -inF \"" + rlit + "\"",
                        repo_root.string(), 4000, 2500, nullptr);
                }
                std::istringstream gss(grep_hits);
                std::string gline;
                std::vector<std::string> real_defs;
                while (std::getline(gss, gline)) {
                    std::string gt = trim_ws(gline);
                    if (gt.empty()) continue;
                    std::string glow = to_lower_ascii(gt);
                    if (glow.find("/test/") != std::string::npos || glow.rfind("test/", 0) == 0 || glow.find(".md:") != std::string::npos) continue;
                    if (glow.rfind(to_lower_ascii(canonical_rel) + ":", 0) == 0) continue;
                    real_defs.push_back(gt.substr(0, 140));
                    if (real_defs.size() >= 4) break;
                }
                if (!real_defs.empty()) {
                    std::ostringstream err_ss;
                    err_ss << "[Error: Wrong file cited for route '" << rlit << "'! Primary file '" << canonical_rel
                           << "' does NOT contain '" << rlit << "' anywhere in its source code.\n"
                           << "Actual repository definition(s) of '" << rlit << "':\n";
                    for (const auto& rd : real_defs) err_ss << "  " << rd << "\n";
                    err_ss << "Read that file around the cited line and re-call record_finding(...) with the exact file and start_line..end_line!]";
                    return err_ss.str();
                }
            }
        }

        std::ostringstream slice_ss;
        for (int ln = start_line; ln <= capped_end; ++ln) {
            slice_ss << ln << ": " << lines[ln - 1];
            if (ln < capped_end) slice_ss << "\n";
        }
        verbatim_slice = slice_ss.str();
        end_line = capped_end;
    }

    // Validate & slice additional_locations if provided (with relevance check on secondary code files)
    auto extract_topic_keywords = [&](const std::string& text) -> std::unordered_set<std::string> {
        static const std::unordered_set<std::string> kStop = {
            "public", "private", "protected", "static", "final", "class", "return", "string", "boolean",
            "config", "configuration", "default", "defaults", "service", "services", "gateway", "value",
            "values", "template", "templates", "omitted", "missing", "chart", "method", "request", "check"
        };
        std::unordered_set<std::string> kws;
        std::string cur;
        for (char c : to_lower_ascii(text)) {
            if (std::isalnum((unsigned char)c)) cur.push_back(c);
            else {
                if (cur.size() >= 5 && !kStop.count(cur)) kws.insert(cur);
                cur.clear();
            }
        }
        if (cur.size() >= 5 && !kStop.count(cur)) kws.insert(cur);
        return kws;
    };
    auto finding_keywords = extract_topic_keywords(title + " " + caller_trace + " " + args.value("applicability", ""));

    std::vector<CodeLocation> extra_locs;
    std::string dropped_loc_note;
    if (args.contains("additional_locations") && args["additional_locations"].is_array()) {
        for (const auto& item : args["additional_locations"]) {
            if (!item.is_object()) continue;
            std::string af = item.value("file", "");
            int asl = item.value("start_line", 1);
            int ael = item.value("end_line", asl);
            fs::path a_abs;
            std::string a_rel;
            if (!resolve_file_in_repo(repo_root, af, a_abs, a_rel)) {
                return "[Error: additional_locations file '" + af + "' does not exist in repository.]";
            }
            std::vector<std::string> alines;
            if (!read_all_lines_utf8(a_abs, alines) || asl < 1 || ael < asl || ael > (int)alines.size()) {
                return "[Error: Invalid line range " + std::to_string(asl) + "-" + std::to_string(ael) +
                       " in additional_locations for '" + a_rel + "' (has " + std::to_string(alines.size()) + " lines).]";
            }
            int acap = std::min(ael, asl + 30);

            // Guard against copying primary config line numbers onto a different source class (e.g. config.yaml#L89 -> AppConfiguration.java#L85-L89)
            std::string a_ext = to_lower_ascii(a_abs.extension().string());
            bool is_secondary_code = (a_rel != canonical_rel) &&
                (a_ext == ".java" || a_ext == ".kt" || a_ext == ".ts" || a_ext == ".tsx" ||
                 a_ext == ".js" || a_ext == ".py" || a_ext == ".go" || a_ext == ".cs" || a_ext == ".rs" || a_ext == ".cpp");
            if (is_secondary_code && !finding_keywords.empty()) {
                int w_start = std::max(1, asl - 6);
                int w_end = std::min((int)alines.size(), acap + 6);
                std::string window_low;
                for (int ln = w_start; ln <= w_end; ++ln) {
                    std::string tln = trim_ws(alines[ln - 1]);
                    if (tln.empty() || tln.rfind("import ", 0) == 0 || tln.rfind("package ", 0) == 0 ||
                        tln.rfind("//", 0) == 0 || tln.rfind("*", 0) == 0) {
                        continue;
                    }
                    window_low += to_lower_ascii(tln) + "\n";
                }
                bool any_kw_match = false;
                for (const auto& kw : finding_keywords) {
                    if (window_low.find(kw) != std::string::npos) {
                        any_kw_match = true;
                        break;
                    }
                }
                if (!any_kw_match) {
                    dropped_loc_note += " [Note: Omitted mismatched additional_location '" + a_rel + "#L" +
                        std::to_string(asl) + "-L" + std::to_string(acap) + "' because those lines do not reference this finding's symbols.]";
                    continue;
                }
            }

            // Skip duplicate or sub-interval additional_locations overlapping >=65% with primary range or already-added secondary range
            auto ranges_substantially_overlap = [](int s1, int e1, int s2, int e2) -> bool {
                int os = std::max(s1, s2);
                int oe = std::min(e1, e2);
                if (oe < os) return (std::abs(s1 - s2) <= 3 && std::abs(e1 - e2) <= 3);
                int ov = oe - os + 1;
                int min_len = std::max(1, std::min(e1 - s1 + 1, e2 - s2 + 1));
                return ((double)ov / (double)min_len) >= 0.65;
            };
            if (a_rel == canonical_rel && ranges_substantially_overlap(asl, acap, start_line, end_line)) {
                continue;
            }
            bool dup_extra = false;
            for (const auto& prev_al : extra_locs) {
                if (prev_al.file == a_rel && ranges_substantially_overlap(prev_al.start_line, prev_al.end_line, asl, acap)) {
                    dup_extra = true;
                    break;
                }
            }
            if (dup_extra) continue;

            std::ostringstream ass;
            for (int ln = asl; ln <= acap; ++ln) {
                ass << ln << ": " << alines[ln - 1];
                if (ln < acap) ass << "\n";
            }
            extra_locs.push_back({a_rel, asl, acap, ass.str()});
        }
    }

    // Auto-attach cross-file helper method definitions cited in both verbatim_slice and the finding's prose
    // (e.g. `httpUtils.processAuthorizationAccessToken(exchange)` -> attaches `HttpUtils.java#L123-L143`)
    // so every rendered PDF/Markdown finding card is 100% self-proving to cold external reviewers!
    if (git_sha.empty() && extra_locs.size() < 4) {
        static const std::unordered_set<std::string> kSkipHelperRecvs = {
            "this", "super", "exchange", "request", "response", "headers", "cookies", "params",
            "client", "service", "config", "configuration", "logger", "log", "objectmapper",
            "string", "collections", "objects", "optional", "builder", "context", "system",
            "session", "sessionstore", "map", "list", "set", "uri", "url", "http", "json"
        };
        std::string prose_low = to_lower_ascii(
            title + " " + caller_trace + " " + args.value("attack_mechanics", "") + " " + args.value("applicability", "")
        );
        static const std::regex re_helper_inv(R"(\b([a-z][A-Za-z0-9_]{3,})\.([a-z][A-Za-z0-9_]{5,})\s*\()");
        std::unordered_set<std::string> seen_helpers;
        for (std::sregex_iterator it_h(verbatim_slice.begin(), verbatim_slice.end(), re_helper_inv), end_h;
             it_h != end_h && extra_locs.size() < 4; ++it_h) {
            std::string recv_raw = (*it_h)[1].str();
            std::string meth_raw = (*it_h)[2].str();
            std::string recv_low = to_lower_ascii(recv_raw);
            std::string meth_low = to_lower_ascii(meth_raw);
            if (kSkipHelperRecvs.count(recv_low)) continue;
            if (!seen_helpers.insert(recv_low + "." + meth_low).second) continue;
            if (prose_low.find(meth_low) == std::string::npos) continue;

            // Skip if an existing additional_location already includes this method's declaration/body
            bool already_covered = false;
            for (const auto& ex_al : extra_locs) {
                if (to_lower_ascii(ex_al.verbatim_code).find(meth_low + "(") != std::string::npos) {
                    already_covered = true;
                    break;
                }
            }
            if (already_covered) continue;

            // Locate matching <Receiver>.* source file inside repo_root
            std::error_code walk_ec;
            fs::path matched_helper_abs;
            int match_files = 0;
            fs::recursive_directory_iterator wit(repo_root, fs::directory_options::skip_permission_denied, walk_ec), wend;
            for (; wit != wend; wit.increment(walk_ec)) {
                if (walk_ec) { walk_ec.clear(); continue; }
                if (wit.depth() > 10) { wit.disable_recursion_pending(); continue; }
                std::string dn = wit->path().filename().string();
                if (wit->is_directory(walk_ec)) {
                    if (dn == ".git" || dn == "node_modules" || dn == "target" || dn == "build" || dn == "test") {
                        wit.disable_recursion_pending();
                    }
                    continue;
                }
                if (!wit->is_regular_file(walk_ec)) continue;
                if (to_lower_ascii(wit->path().stem().string()) == recv_low) {
                    matched_helper_abs = wit->path();
                    if (++match_files > 1) break;
                }
            }
            if (match_files != 1) continue;

            std::error_code rel_ec;
            std::string h_rel = fs::relative(matched_helper_abs, repo_root, rel_ec).generic_string();
            if (rel_ec || h_rel.empty() || h_rel == canonical_rel) continue;

            std::vector<std::string> hlines;
            if (!read_all_lines_utf8(matched_helper_abs, hlines) || hlines.empty()) continue;

            int decl_ln = 0;
            for (int ln = 1; ln <= (int)hlines.size(); ++ln) {
                std::string tl = trim_ws(hlines[ln - 1]);
                if (tl.empty() || tl.rfind("//", 0) == 0 || tl.rfind("*", 0) == 0) continue;
                std::string ll = to_lower_ascii(tl);
                if (ll.find(meth_low + "(") != std::string::npos &&
                    (ll.find("public ") != std::string::npos || ll.find("protected ") != std::string::npos ||
                     ll.find("private ") != std::string::npos || ll.find("def ") != std::string::npos ||
                     ll.find("func ") != std::string::npos || ll.find("function ") != std::string::npos ||
                     tl.back() == '{')) {
                    decl_ln = ln;
                    break;
                }
            }
            if (decl_ln <= 0) continue;

            int hsl = decl_ln;
            int hel = std::min((int)hlines.size(), decl_ln + 20);
            std::ostringstream hss;
            for (int ln = hsl; ln <= hel; ++ln) {
                hss << ln << ": " << hlines[ln - 1];
                if (ln < hel) hss << "\n";
            }
            extra_locs.push_back({h_rel, hsl, hel, hss.str()});
        }
    }

    auto existing = load_findings_ledger_unlocked(audit_dir);
    std::string fp = fnv1a_hex(canonical_rel + ":" + std::to_string(start_line) + ":" + std::to_string(end_line) + ":" + git_sha + ":" + to_lower_ascii(title.substr(0, 48)));

    AuditFindingRecord rec;
    rec.fingerprint = fp;
    rec.slice = current_slice.empty() ? args.value("slice", "audit") : current_slice;
    rec.severity = normalize_severity(args.value("severity", "Medium"));
    rec.title = title;
    rec.cwe = trim_ws(args.value("cwe", ""));
    rec.file = canonical_rel;
    rec.start_line = start_line;
    rec.end_line = end_line;
    rec.verbatim_code = verbatim_slice;
    rec.additional_locations = std::move(extra_locs);
    rec.git_commit_sha = git_sha;
    rec.head_sha = head_sha;
    rec.applicability = trim_ws(args.value("applicability", ""));
    rec.caller_trace = caller_trace;
    rec.attack_mechanics = trim_ws(args.value("attack_mechanics", ""));
    rec.remediation = trim_ws(args.value("remediation", ""));
    rec.critic_status = "pending";

    // Auto-correct 1–2 char LLM transcription typos on long high-entropy tokens/credentials against verbatim_code
    // (e.g. "Ex4mpl3Rand0mT0k3nX" in prose -> exact "Ex4mpl3Rand0mT0k3nY" from git/disk verbatim_slice)
    {
        std::vector<std::string> verbatim_long_toks;
        std::unordered_set<std::string> verbatim_exact_set;
        auto collect_long_toks = [&](const std::string& src_txt) {
            std::string cur_v;
            auto flush_v = [&]() {
                if (cur_v.size() >= 14) {
                    bool has_digit_or_mixed = false;
                    bool has_up = false, has_lo = false;
                    for (char ch : cur_v) {
                        if (std::isdigit((unsigned char)ch)) has_digit_or_mixed = true;
                        if (std::isupper((unsigned char)ch)) has_up = true;
                        if (std::islower((unsigned char)ch)) has_lo = true;
                    }
                    if (has_up && has_lo) has_digit_or_mixed = true;
                    if (has_digit_or_mixed && verbatim_exact_set.insert(cur_v).second) {
                        verbatim_long_toks.push_back(cur_v);
                    }
                }
                cur_v.clear();
            };
            for (char ch : src_txt) {
                if (std::isalnum((unsigned char)ch) || ch == '-' || ch == '_') cur_v.push_back(ch);
                else flush_v();
            }
            flush_v();
        };
        collect_long_toks(rec.verbatim_code);
        for (const auto& al : rec.additional_locations) collect_long_toks(al.verbatim_code);

        auto fix_prose_typos = [&](std::string& prose) {
            if (prose.empty() || verbatim_long_toks.empty()) return;
            std::string out_p;
            out_p.reserve(prose.size());
            size_t i = 0;
            while (i < prose.size()) {
                if (std::isalnum((unsigned char)prose[i]) || prose[i] == '-' || prose[i] == '_') {
                    size_t j = i;
                    while (j < prose.size() && (std::isalnum((unsigned char)prose[j]) || prose[j] == '-' || prose[j] == '_')) j++;
                    std::string tok = prose.substr(i, j - i);
                    if (tok.size() >= 14 && !verbatim_exact_set.count(tok)) {
                        for (const auto& vt : verbatim_long_toks) {
                            if (std::abs((int)tok.size() - (int)vt.size()) <= 1) {
                                size_t dist = edit_distance_ci(tok, vt);
                                if (dist <= 2) {
                                    tok = vt;
                                    break;
                                }
                            }
                        }
                    }
                    out_p += tok;
                    i = j;
                } else {
                    out_p.push_back(prose[i]);
                    i++;
                }
            }
            prose = std::move(out_p);
        };
        fix_prose_typos(rec.title);
        fix_prose_typos(rec.attack_mechanics);
        fix_prose_typos(rec.applicability);
        fix_prose_typos(rec.remediation);
    }

    bool updated = false;
    for (auto& ex : existing) {
        if (ex.fingerprint == fp ||
            (ex.file == rec.file && ex.git_commit_sha == git_sha && to_lower_ascii(ex.title) == to_lower_ascii(rec.title))) {
            rec.id = ex.id;
            ex = rec;
            updated = true;
            break;
        }
    }
    if (!updated) {
        std::ostringstream id_ss;
        id_ss << "FINDING-" << std::setw(3) << std::setfill('0') << (existing.size() + 1);
        rec.id = id_ss.str();
        existing.push_back(rec);
    }

    save_findings_ledger_unlocked(audit_dir, existing);
    int line_cnt = std::max(1, end_line - start_line + 1);
    return "[Recorded " + rec.id + " (" + rec.severity + "): \"" + rec.title + "\" at " +
           rec.file + "#L" + std::to_string(rec.start_line) + "-L" + std::to_string(rec.end_line) +
           " — " + std::to_string(line_cnt) + " verbatim disk line(s) locked in findings_ledger.jsonl]" + dropped_loc_note;
}

std::string record_ruled_out_tool(const json& args, const std::string& session_id) {
    std::lock_guard<std::mutex> lock(g_audit_mutex);
    std::string sid = sanitize_session_id(session_id.empty() ? g_active_audit_session_id : session_id);
    fs::path audit_dir = get_audit_session_dir(sid);
    fs::path repo_root = resolve_audit_repo_root_unlocked(sid);

    AuditRuledOutRecord rec;
    rec.area = trim_ws(args.value("area", ""));
    std::string raw_file = trim_ws(args.value("file", ""));
    fs::path f_abs;
    std::string f_rel;
    bool file_resolved = resolve_file_in_repo(repo_root, raw_file, f_abs, f_rel);
    rec.file = file_resolved ? f_rel : raw_file;
    rec.start_line = args.value("start_line", 0);
    rec.end_line = args.value("end_line", 0);
    rec.reason = trim_ws(args.value("reason", ""));
    rec.source = "agent";

    if (rec.area.empty() || rec.reason.empty()) {
        return "[Error: record_ruled_out requires non-empty 'area' and 'reason'.]";
    }

    // Skip self-referential deduplication memos (e.g. "already locked as FINDING-001 / avoid double-counting")
    // so Verified Safe Controls only lists genuine safe controls rather than pre-dedup finding numbers.
    {
        std::string combined_low = to_lower_ascii(rec.area + " " + rec.reason);
        if (combined_low.find("already locked as finding") != std::string::npos ||
            combined_low.find("captured separately as finding") != std::string::npos ||
            combined_low.find("double-counting") != std::string::npos) {
            return "[Recorded Ruled-Out Check: deduplication memo acknowledged (omitted from Verified Safe Controls table).]";
        }
    }

    // Deterministic False Rule-Out Guard: if the agent claims 'file' is safe because it invokes a specific
    // security gate/verifier receiver (e.g. "verifies the JWT via accessGate.gate()"), verify that receiver
    // actually exists in 'file' on disk!
    if (file_resolved) {
        std::string ext = to_lower_ascii(f_abs.extension().string());
        if (ext == ".java" || ext == ".kt" || ext == ".ts" || ext == ".tsx" || ext == ".js" ||
            ext == ".py" || ext == ".go" || ext == ".cs" || ext == ".rs" || ext == ".cpp" ||
            ext == ".hpp" || ext == ".h" || ext == ".c" || ext == ".cc" || ext == ".cu") {
            std::ifstream in(f_abs, std::ios::binary);
            std::string src((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            std::string src_low = to_lower_ascii(src);
            std::string stem_low = to_lower_ascii(f_abs.stem().string());

            // 1. Verify standalone cited sanitizer/limit/guard function calls `fn_name(...)` exist in file or repository
            {
                static const std::regex re_fn_claim(R"(\b([A-Za-z_][A-Za-z0-9_]{6,})\s*\()");
                for (std::sregex_iterator fit(rec.reason.begin(), rec.reason.end(), re_fn_claim), fend; fit != fend; ++fit) {
                    std::string fn = (*fit)[1].str();
                    std::string fn_low = to_lower_ascii(fn);
                    bool is_sec_helper_claim =
                        fn_low.find("stbi_set_") == 0 ||
                        fn_low.find("limit") != std::string::npos ||
                        fn_low.find("sanitiz") != std::string::npos ||
                        fn_low.find("validat") != std::string::npos ||
                        fn_low.find("verif") != std::string::npos ||
                        fn_low.find("escap") != std::string::npos ||
                        fn_low.find("check_") == 0 ||
                        fn_low.find("enforce_") == 0;
                    if (is_sec_helper_claim && src_low.find(fn_low) == std::string::npos) {
                        std::string repo_hit = run_process_capture(
                            "git grep -inF \"" + fn + "\" -- src/ include/",
                            repo_root.string(), 3000, 1024, nullptr);
                        if (trim_ws(repo_hit).empty()) {
                            return "[Error: False rule-out rejected! Claimed function '" + fn +
                                   "(...)' does NOT exist in '" + f_rel + "' or anywhere in the repository! "
                                   "Never invent non-existent library/guard functions — re-read '" + f_rel +
                                   "' and verify only real symbols present on disk.]";
                        }
                    }
                }
            }

            // 2. Reject false 'dead code' / 'zero callers' claims when exported entrypoints in 'f_rel' have live callers
            {
                std::string ro_check_low = to_lower_ascii(rec.area + " " + rec.reason);
                bool claims_dead_code =
                    ro_check_low.find("dead code") != std::string::npos ||
                    ro_check_low.find("zero callers") != std::string::npos ||
                    ro_check_low.find("0 callers") != std::string::npos ||
                    ro_check_low.find("no callers") != std::string::npos ||
                    ro_check_low.find("never called") != std::string::npos ||
                    ro_check_low.find("unused file") != std::string::npos;
                if (claims_dead_code && !stem_low.empty()) {
                    std::vector<std::string> probe_syms;
                    static const std::regex re_reg_fn(R"(\b(register_[A-Za-z0-9_]+|start_[A-Za-z0-9_]+|run_[A-Za-z0-9_]+)\s*\()");
                    for (std::sregex_iterator sit(src.begin(), src.end(), re_reg_fn), send_it; sit != send_it; ++sit) {
                        std::string sym = (*sit)[1].str();
                        if (std::find(probe_syms.begin(), probe_syms.end(), sym) == probe_syms.end()) {
                            probe_syms.push_back(sym);
                        }
                        if (probe_syms.size() >= 4) break;
                    }
                    probe_syms.push_back(f_abs.stem().string() + ".hpp");
                    for (const auto& sym : probe_syms) {
                        std::string hits = run_process_capture(
                            "git grep -nF \"" + sym + "\" -- src/",
                            repo_root.string(), 3500, 2000, nullptr);
                        std::istringstream hss(hits);
                        std::string hln;
                        while (std::getline(hss, hln)) {
                            std::string ht = trim_ws(hln);
                            if (ht.empty()) continue;
                            if (to_lower_ascii(ht).rfind(to_lower_ascii(f_rel) + ":", 0) == 0) continue;
                            if (to_lower_ascii(ht).find(".hpp:") != std::string::npos && sym.find(".hpp") == std::string::npos) continue;
                            return "[Error: False 'dead code' rule-out rejected! '" + f_rel + "' IS actively wired/called in production at:\n  " +
                                   ht.substr(0, 140) + "\nInspect the live attack surface of '" + f_rel + "' and call record_finding(...) if vulnerable!]";
                        }
                    }
                }
            }

            static const std::unordered_set<std::string> kGenericReceivers = {
                "exchange", "request", "response", "client", "service", "config", "configuration",
                "logger", "objectmapper", "httputils", "headers", "session", "system", "string",
                "collections", "objects", "optional", "builder", "context", "filter", "handler",
                "oparesult", "policyservice", "opaservice", "claims", "token", "result", "input"
            };
            static const std::regex re_call_claim(R"(\b([A-Za-z_][A-Za-z0-9_]{4,})\.([A-Za-z_][A-Za-z0-9_]{2,})\s*\()");
            for (std::sregex_iterator it(rec.reason.begin(), rec.reason.end(), re_call_claim), end; it != end; ++it) {
                std::string recv = (*it)[1].str();
                std::string recv_low = to_lower_ascii(recv);
                if (recv_low == stem_low || kGenericReceivers.count(recv_low)) continue;
                // Only enforce on security-gate/validator/verifier/provider/policy/store receivers
                bool looks_like_sec_gate =
                    recv_low.find("gate") != std::string::npos ||
                    recv_low.find("validat") != std::string::npos ||
                    recv_low.find("verif") != std::string::npos ||
                    recv_low.find("jwt") != std::string::npos ||
                    recv_low.find("oauth") != std::string::npos ||
                    recv_low.find("oidc") != std::string::npos ||
                    recv_low.find("guard") != std::string::npos ||
                    recv_low.find("authoriz") != std::string::npos;
                if (looks_like_sec_gate && src_low.find(recv_low) == std::string::npos) {
                    return "[Error: False rule-out rejected! Inspected file '" + f_rel +
                           "' does NOT contain '" + recv + "' anywhere in its source code (claimed via '" +
                           (*it)[0].str() + ")'). Do NOT assume a gateway/handler invokes '" + recv +
                           "' from Javadoc or method names — re-read '" + f_rel +
                           "' and helper implementations, and call record_finding(...) if cryptographic verification is missing!]";
                }
            }

            // Conditional-Gate False Rule-Out Guard (conditional auth bypass before policy evaluation):
            // Reject ruling out an OPA/policy token check when `isAuthorized(...)` / `authorizeRequest(...)` ONLY executes
            // inside a conditional subscription/auth block while `policyAllows` / `.evaluate(...)` runs unconditionally outside it!
            std::string ro_low = to_lower_ascii(rec.area + " " + rec.reason);
            bool claims_token_verified =
                (ro_low.find("opa") != std::string::npos || ro_low.find("policy") != std::string::npos || ro_low.find("token") != std::string::npos) &&
                (ro_low.find("isauthorized") != std::string::npos || ro_low.find("authorizerequest") != std::string::npos ||
                 ro_low.find("signature") != std::string::npos || ro_low.find("verif") != std::string::npos);
            if (claims_token_verified &&
                src_low.find("processauthorizationaccesstoken(") != std::string::npos &&
                (src_low.find(".evaluate(") != std::string::npos || src_low.find("policyallows(") != std::string::npos) &&
                src_low.find("requiressubscription()") != std::string::npos) {
                std::vector<std::string> flines;
                if (read_all_lines_utf8(f_abs, flines) && !flines.empty()) {
                    int brace_depth = 0;
                    int method_depth = -1;
                    int req_sub_depth = -1;
                    int req_sub_start_ln = 0, req_sub_end_ln = 0;
                    int cond_verifiers = 0, uncond_verifiers_in_method = 0;
                    int uncond_opa_ln = 0;
                    bool in_blk = false;
                    // First pass: locate `if (...requiresSubscription()...)` and its enclosing method brace depth
                    for (int ln = 1; ln <= (int)flines.size(); ++ln) {
                        std::string tln = trim_ws(flines[ln - 1]);
                        if (in_blk) { if (tln.find("*/") != std::string::npos) in_blk = false; continue; }
                        if (tln.rfind("/*", 0) == 0) { if (tln.find("*/") == std::string::npos) in_blk = true; continue; }
                        if (tln.empty() || tln.rfind("//", 0) == 0 || tln.rfind("*", 0) == 0) continue;
                        std::string ll = to_lower_ascii(tln);

                        if (req_sub_start_ln == 0 &&
                            (ll.rfind("if (", 0) == 0 || ll.rfind("if(", 0) == 0) &&
                            ll.find("requiressubscription()") != std::string::npos &&
                            ll.find("!client.requiressubscription()") == std::string::npos &&
                            ll.find("!requiressubscription()") == std::string::npos) {
                            method_depth = brace_depth; // brace_depth inside the enclosing method (e.g. authorize())
                            req_sub_depth = brace_depth;
                            req_sub_start_ln = ln;
                        }

                        if (req_sub_start_ln > 0 && method_depth >= 0) {
                            bool has_verifier =
                                ll.find("httputils.isauthorized(") != std::string::npos ||
                                ll.find("httputils.authorizerequest(") != std::string::npos ||
                                ll.find("accessgate.") != std::string::npos ||
                                ll.find("jwtprocessor.") != std::string::npos;
                            if (has_verifier) {
                                if (req_sub_depth >= 0) cond_verifiers++;
                                else uncond_verifiers_in_method++;
                            }
                            if (req_sub_depth < 0 && uncond_opa_ln == 0 &&
                                (ll.find("policyallows(") != std::string::npos || ll.find(".evaluate(") != std::string::npos) &&
                                ll.find("private boolean policyallows") == std::string::npos) {
                                uncond_opa_ln = ln;
                            }
                        }

                        for (char ch : tln) {
                            if (ch == '{') brace_depth++;
                            else if (ch == '}') {
                                brace_depth--;
                                if (req_sub_depth >= 0 && brace_depth <= req_sub_depth) {
                                    req_sub_depth = -1;
                                    req_sub_end_ln = ln;
                                }
                                if (method_depth >= 0 && brace_depth < method_depth) {
                                    method_depth = -1; // Exited the enclosing method (e.g. authorize())
                                }
                            }
                        }
                    }

                    if (cond_verifiers > 0 && uncond_verifiers_in_method == 0 && uncond_opa_ln > 0) {
                        int s_show = std::max(1, req_sub_start_ln - 12);
                        int e_show = std::min((int)flines.size(), uncond_opa_ln + 24);
                        std::ostringstream err_ss;
                        err_ss << "[Error: False rule-out rejected! In '" << f_rel << "', 'httpUtils.isAuthorized(...)' is ONLY executed inside "
                               << "'if (client.requiresSubscription())' (lines " << req_sub_start_ln << "-" << req_sub_end_ln << ")! "
                               << "When 'requiresSubscription()' is false (secured: false) and 'policyGoverned' (opa-rego) is true, execution SKIPS lines "
                               << req_sub_start_ln << "-" << req_sub_end_ln << " and reaches line " << uncond_opa_ln
                               << " (policy evaluator '.evaluate(...)') with the raw, UNVERIFIED Bearer token! Actual disk lines:\n";
                        for (int ln = s_show; ln <= e_show; ++ln) {
                            err_ss << "  " << ln << ": " << flines[ln - 1] << "\n";
                        }
                        err_ss << "Call record_finding(...) (Critical) IMMEDIATELY citing '" << f_rel << "' lines " << std::max(1, req_sub_start_ln - 41)
                               << "-" << std::min((int)flines.size(), uncond_opa_ln + 5) << "!]";
                        return err_ss.str();
                    }
                }
            }
        }
    }

    append_ruled_out_unlocked(audit_dir, rec);
    return "[Recorded Ruled-Out Check: " + rec.area + " (" + rec.file + ") saved to ruled_out_ledger.jsonl]";
}

// ════════════════════════════════════════════════════════════════════════════════
//  Upgrade 2: Repo CamelCase Symbol & Class-Name Existence Verifier
// ════════════════════════════════════════════════════════════════════════════════

SymbolCheckResult verify_repo_symbols_in_report(
    const std::string& markdown_report,
    const std::vector<std::string>& candidate_repo_roots)
{
    SymbolCheckResult res;
    if (markdown_report.empty() || candidate_repo_roots.empty()) return res;

    // Curated standard JDK / Jakarta / Undertow / Nimbus / Spring / Jackson / Netty / OpenTelemetry framework types
    // that are legitimate library names (though if cited as a repo-used class, we still check token occurrence!)
    static const std::unordered_set<std::string> kStdFrameworkAllowlist = {
        "HttpServerExchange", "HttpHandler", "RoutingHandler", "PathTemplateHandler",
        "DefaultJWTProcessor", "ConfigurableJWTProcessor", "JWSVerificationKeySelector",
        "DefaultJWTClaimsVerifier", "JWTClaimsSetVerifier", "RemoteJWKSet",
        "X509TrustManager", "X509ExtendedTrustManager", "TrustManagerFactory", "KeyManagerFactory",
        "SSLContext", "SSLParameters", "HttpURLConnection", "HttpClient",
        "SecurityFilterChain", "ServerHttpSecurity", "OncePerRequestFilter", "CorsConfiguration",
        "CorsConfigurationSource", "UrlBasedCorsConfigurationSource",
        "ClientRegistrationRepository", "OAuth2AuthorizedClientManager", "OAuth2AuthorizedClientService",
        "JwtDecoder", "NimbusJwtDecoder", "ReactiveJwtDecoder", "BearerTokenAuthenticationFilter",
        "ObjectMapper", "JsonNode", "DocumentBuilderFactory", "SAXParserFactory"
    };

    // Index all repo file stems, declared classes, AND identifier tokens in production source files
    std::unordered_set<std::string> repo_declared_symbols;
    std::unordered_set<std::string> all_repo_tokens;
    std::string primary_root;

    static const std::regex re_type_decl(R"(\b(?:class|interface|enum|record)\s+([A-Z][A-Za-z0-9_]+)\b)");
    static const std::regex re_ident(R"(\b[A-Z][A-Za-z0-9_]{3,}\b)");

    std::error_code ec;
    for (const auto& rstr : candidate_repo_roots) {
        fs::path root(rstr);
        if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) continue;
        if (primary_root.empty()) primary_root = rstr;

        fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec), end_it;
        for (; it != end_it; it.increment(ec)) {
            if (ec) { ec.clear(); continue; }
            std::string dn = it->path().filename().string();
            if (it->is_directory(ec)) {
                if (dn == ".git" || dn == "node_modules" || dn == "target" || dn == "build" || dn == "__pycache__") {
                    it.disable_recursion_pending();
                }
                continue;
            }
            if (is_benchmark_artifact_filename(dn)) continue;
            std::string stem = it->path().stem().string();
            if (!stem.empty() && std::isupper((unsigned char)stem[0])) {
                repo_declared_symbols.insert(stem);
                all_repo_tokens.insert(stem);
            }
            std::string ext = to_lower_ascii(it->path().extension().string());
            if (ext == ".java" || ext == ".kt" || ext == ".ts" || ext == ".tsx" || ext == ".js" ||
                ext == ".py" || ext == ".go" || ext == ".cs" || ext == ".rs" || ext == ".cpp" || ext == ".hpp") {
                std::ifstream in(it->path(), std::ios::binary);
                std::string src((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                for (std::sregex_iterator dit(src.begin(), src.end(), re_type_decl), dend; dit != dend; ++dit) {
                    repo_declared_symbols.insert((*dit)[1].str());
                }
                for (std::sregex_iterator tit(src.begin(), src.end(), re_ident), tend; tit != tend; ++tit) {
                    all_repo_tokens.insert((*tit)[0].str());
                }
            }
        }
    }

    if (repo_declared_symbols.empty()) return res;

    // Scan prose & inline backticks outside remediation sections for architecture-suffixed CamelCase symbols
    static const std::regex re_arch_sym(
        R"(\b([A-Z][A-Za-z0-9_]{2,}(?:Gateway|Service|Provider|Utils|Util|Policy|Filter|Controller|Store|Handler|Config|Configuration|Manager|Processor|Validator|Builder|Registry))\b)"
    );

    std::istringstream rss(markdown_report);
    std::string line;
    bool in_fence = false;
    bool in_remediation = false;
    std::unordered_set<std::string> flagged;

    while (std::getline(rss, line)) {
        std::string trimmed = trim_ws(line);
        if (trimmed.rfind("```", 0) == 0) {
            in_fence = !in_fence;
            continue;
        }
        std::string low = to_lower_ascii(trimmed);
        if (!in_fence && !low.empty() && (low[0] == '#' || low.rfind("**", 0) == 0 || low.rfind("- **", 0) == 0)) {
            if (low.find("remediat") != std::string::npos || low.find("recommend") != std::string::npos ||
                low.find("mitigat") != std::string::npos || low.find("proposed") != std::string::npos ||
                low.find("fix") != std::string::npos || low.find("phase ") != std::string::npos) {
                in_remediation = true;
            } else if (low[0] == '#' || low.find("affected") != std::string::npos ||
                       low.find("mechanic") != std::string::npos || low.find("evidence") != std::string::npos ||
                       low.find("finding") != std::string::npos) {
                in_remediation = false;
            }
        }
        if (in_remediation) continue;
        // Skip lines mentioning git history / deleted commits where old classes might be discussed
        if (low.find("git history") != std::string::npos || low.find("commit ") != std::string::npos ||
            low.find("deleted") != std::string::npos) {
            continue;
        }

        for (std::sregex_iterator it(line.begin(), line.end(), re_arch_sym), end_it; it != end_it; ++it) {
            std::string sym = (*it)[1].str();
            if (flagged.count(sym) > 0) continue;
            if (repo_declared_symbols.count(sym) > 0) continue;
            if (all_repo_tokens.count(sym) > 0) continue;
            if (kStdFrameworkAllowlist.count(sym) > 0) continue;

            flagged.insert(sym);
            auto suggestions = suggest_closest_repo_files(sym, primary_root, 3);
            std::string msg = "Unverified class/symbol '" + sym + "' does not exist anywhere in the repository.";
            if (!suggestions.empty()) {
                msg += " Did you mean: ";
                for (size_t i = 0; i < suggestions.size(); ++i) {
                    if (i > 0) msg += ", ";
                    msg += "'" + suggestions[i] + "'";
                }
                msg += "?";
            }
            res.errors.push_back(msg);
        }
    }

    res.ok = res.errors.empty();
    return res;
}

// ════════════════════════════════════════════════════════════════════════════════
//  Upgrade 3: Pass-0 Deterministic Recon & Git Forensics (<1s, 0 LLM Tokens)
// ════════════════════════════════════════════════════════════════════════════════

Pass0ReconResult run_pass0_recon(
    const std::string& session_id,
    const std::string& user_prompt,
    const std::vector<std::string>& authorized_paths)
{
    std::lock_guard<std::mutex> lock(g_audit_mutex);
    Pass0ReconResult out;
    out.session_id = sanitize_session_id(session_id.empty() ? "audit_v2" : session_id);
    g_active_audit_session_id = out.session_id;

    fs::path audit_dir = get_audit_session_dir(out.session_id);
    fs::path ws_root = fs::path(moecher::tooling::get_workspace_directory());

    // Remember previous session repo_root_abs so switching repos in the same session resets stale ledgers cleanly
    std::error_code ec;
    std::string prev_repo_abs;
    if (fs::exists(audit_dir / "pass0_recon.json", ec)) {
        try {
            std::ifstream pin(audit_dir / "pass0_recon.json", std::ios::binary);
            json pj_old = json::parse(pin);
            prev_repo_abs = pj_old.value("repo_root_abs", "");
        } catch (...) {}
    }

    fs::path repo_root = resolve_audit_repo_root_unlocked(
        out.session_id, user_prompt, authorized_paths, &out.checked_out_ref, &out.error_message
    );
    if (repo_root.empty() || !fs::exists(repo_root, ec) || !fs::is_directory(repo_root, ec)) {
        out.ok = false;
        if (out.error_message.empty()) {
            out.error_message = "Unable to resolve or clone target repository for security audit.";
        }
        return out;
    }

    g_active_audit_repo_abs = repo_root.generic_string();
    out.repo_root_abs = g_active_audit_repo_abs;

    if (!prev_repo_abs.empty() && to_lower_ascii(prev_repo_abs) != to_lower_ascii(out.repo_root_abs)) {
        fs::remove(audit_dir / "findings_ledger.jsonl", ec);
        fs::remove(audit_dir / "ruled_out_ledger.jsonl", ec);
    }

    fs::path rel_to_ws = fs::relative(repo_root, ws_root, ec);
    if (!ec && !rel_to_ws.empty()) {
        std::string rel_s = rel_to_ws.generic_string();
        if (rel_s != "." && rel_s.rfind("..", 0) != 0) {
            out.repo_rel_prefix = rel_s;
        } else if (rel_s.rfind("..", 0) == 0) {
            // External authorized directory outside workspace (e.g. "D:/repos/app")
            out.repo_rel_prefix = repo_root.generic_string();
            while (!out.repo_rel_prefix.empty() && out.repo_rel_prefix.back() == '/') out.repo_rel_prefix.pop_back();
        }
    } else if (repo_root != ws_root) {
        // Different drive letter on Windows (e.g. workspace on C:/ or E:/dev/... vs target on D:/ or D:/repos/app)
        out.repo_rel_prefix = repo_root.generic_string();
        while (!out.repo_rel_prefix.empty() && out.repo_rel_prefix.back() == '/') out.repo_rel_prefix.pop_back();
    }

    // Detect primary production grep scope for caller-trace checks ("src/main/" for Maven/Gradle, "src/ web/" for C++/Web, etc.)
    if (fs::exists(repo_root / "src/main", ec) && fs::is_directory(repo_root / "src/main", ec)) {
        out.prod_grep_scope = "src/main/";
    } else if (fs::exists(repo_root / "src", ec) && fs::exists(repo_root / "web", ec)) {
        out.prod_grep_scope = "src/ web/";
    } else if (fs::exists(repo_root / "src", ec) && fs::is_directory(repo_root / "src", ec)) {
        out.prod_grep_scope = "src/";
    } else {
        out.prod_grep_scope = ".";
    }

    auto prefix_path = [&](const std::string& rel_in_repo) -> std::string {
        return out.repo_rel_prefix.empty() ? rel_in_repo : (out.repo_rel_prefix + "/" + rel_in_repo);
    };

    // 1. Git HEAD & Automatic Historical vs All-Refs History Leak Scan
    out.head_sha = get_git_head_sha(repo_root, &out.git_present, &out.git_historical_checkout);
    if (out.git_present) {
        std::string ref_scope = out.git_historical_checkout ? "HEAD" : "--all";
        std::string git_path_excl = " -- . \":(exclude)Articles\" \":(exclude)benchmarks\" \":(exclude)minniebench\" \":(exclude)docs\" \":(exclude)graphics\" \":(exclude)whitepaper\" \":(exclude)presentations\" \":(exclude)src/embedded_web.hpp\"";
        // Matches both quoted AND unquoted non-template YAML/.properties/code secrets (excluding {{ Helm }} and ${ENV} placeholders!)
        std::string pickaxe_cmd =
            "git log " + ref_scope +
            " -G\"(vpce-[0-9a-f]+|arn:aws|amazonaws\\.com|BEGIN [A-Z0-9 ]*(PRIVATE KEY|CERTIFICATE)|sk-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{35}|gh[pousr]_[A-Za-z0-9_]{30,}|password[[:space:]]*[:=][[:space:]]*['\\\"]?[A-Za-z0-9+/=._!@-]{6,}|secret[[:space:]]*[:=][[:space:]]*['\\\"]?[A-Za-z0-9+/=._!@-]{6,}|api[_-]?key[[:space:]]*[:=][[:space:]]*['\\\"]?[A-Za-z0-9+/=._!@-]{8,})\""
            " --oneline -n 35" + git_path_excl;
        std::string pickaxe_out = run_process_capture(pickaxe_cmd, repo_root.string(), 12000, 16384, nullptr);
        std::istringstream pss(pickaxe_out);
        std::string gl;
        while (std::getline(pss, gl)) {
            gl = trim_ws(gl);
            if (gl.size() < 8) continue;
            size_t sp = gl.find(' ');
            if (sp == std::string::npos) continue;
            std::string sha = gl.substr(0, sp);
            bool hex_ok = sha.size() >= 7;
            for (char c : sha) if (!std::isxdigit((unsigned char)c)) hex_ok = false;
            if (!hex_ok) continue;
            out.git_hits.push_back({sha, trim_ws(gl.substr(sp + 1)), "secret_or_infra_regex", "Matched secret/infra pickaxe in repository history"});
        }

        // Deleted sensitive file extensions across history
        std::string del_cmd = "git log " + ref_scope + " --diff-filter=D --pretty=format:\"COMMIT:%h %s\" --name-only -n 80";
        std::string del_out = run_process_capture(del_cmd, repo_root.string(), 8000, 32768, nullptr);
        std::istringstream dss(del_out);
        std::string cur_sha, cur_subj;
        while (std::getline(dss, gl)) {
            gl = trim_ws(gl);
            if (gl.empty()) continue;
            if (gl.rfind("COMMIT:", 0) == 0) {
                std::string rest = gl.substr(7);
                size_t sp = rest.find(' ');
                cur_sha = (sp != std::string::npos) ? rest.substr(0, sp) : rest;
                cur_subj = (sp != std::string::npos) ? trim_ws(rest.substr(sp + 1)) : "";
            } else if (!cur_sha.empty()) {
                std::string low_f = to_lower_ascii(gl);
                if (low_f.find("demo") != std::string::npos) continue;
                static const char* kSensExts[] = {".jks", ".p12", ".pfx", ".pem", ".key", ".env", ".keystore", ".truststore", ".crt", ".cer"};
                for (const char* sext : kSensExts) {
                    if (low_f.size() >= strlen(sext) &&
                        low_f.compare(low_f.size() - strlen(sext), strlen(sext), sext) == 0) {
                        out.git_hits.push_back({cur_sha, cur_subj, "deleted_sensitive_file", "Deleted file in history: " + gl});
                        break;
                    }
                }
            }
        }

        // Enrich top Pass-0 Git candidate hits with compact non-empty diff excerpts (<0.5s)
        static const std::regex re_git_interesting(
            R"((vpce-[0-9a-f]+|arn:aws|amazonaws\.com|PRIVATE KEY|BEGIN CERTIFICATE|sk-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{35}|gh[pousr]_[A-Za-z0-9_]{30,}|trustStore|keyStore|password|secret|apiKey|api_key|clientSecret))",
            std::regex::icase
        );
        static const std::regex re_blank_yaml_key(R"(^[+-]\s*[A-Za-z0-9_.-]+\s*:\s*(?:""|''|\{\{.*)?$)");
        size_t max_enrich = std::min<size_t>(15, out.git_hits.size());
        for (size_t gi = 0; gi < max_enrich; ++gi) {
            auto& gh = out.git_hits[gi];
            if (gh.match_kind != "secret_or_infra_regex") continue;
            std::string diff_txt = run_process_capture(
                "git show --no-color --unified=0 " + gh.sha + git_path_excl,
                repo_root.string(), 4500, 24576, nullptr);
            std::istringstream dls(diff_txt);
            std::string dl, cur_diff_file, preview;
            while (std::getline(dls, dl)) {
                if (dl.rfind("+++ b/", 0) == 0) {
                    cur_diff_file = trim_ws(dl.substr(6));
                    continue;
                }
                if ((dl.rfind("+", 0) == 0 || dl.rfind("-", 0) == 0) && dl.rfind("+++", 0) != 0 && dl.rfind("---", 0) != 0) {
                    if (std::regex_match(dl, re_blank_yaml_key)) continue;
                    if (std::regex_search(dl, re_git_interesting)) {
                        std::string snippet = (cur_diff_file.empty() ? "" : (cur_diff_file + ": ")) + trim_ws(dl).substr(0, 120);
                        if (preview.size() + snippet.size() < 420) {
                            if (!preview.empty()) preview += " | ";
                            preview += snippet;
                        }
                    }
                }
            }
            if (!preview.empty()) {
                gh.detail = preview;
            }
        }
    }

    // 2. Walk Repo Tree: Categorize Files into Slices A–D (Polyglot: C++/CUDA/Metal/Web/Rust/Go/Python/TS/Java!)
    struct RankedFile { int prio; std::string label; };
    std::vector<RankedFile> ranked_a, ranked_b, ranked_c, ranked_d;
    std::vector<std::string> doc_files;
    std::vector<std::string> slice_a_sinks, slice_b_sinks, slice_c_sinks, slice_d_sinks;
    int bff_signal_score = 0;
    int cpp_file_count = 0;

    fs::recursive_directory_iterator it(repo_root, fs::directory_options::skip_permission_denied, ec), end_it;
    for (; it != end_it; it.increment(ec)) {
        if (ec) { ec.clear(); continue; }
        std::string dn = it->path().filename().string();
        std::string dn_low = to_lower_ascii(dn);
        if (it->is_directory(ec)) {
            if (dn == ".git" || dn == "node_modules" || dn == "target" || dn == "build" ||
                dn == "dist" || dn == "__pycache__" || dn == ".idea" || dn == ".vscode" ||
                dn == ".moecher_runtime" || dn == "workspace" || dn == "sessions" || dn == "scratch" ||
                dn == "models" || dn == "offload" || dn_low == "articles" || dn_low == "benchmarks" ||
                dn_low == "minniebench" || dn_low == "presentations" || dn_low == "whitepaper" ||
                dn_low == "graphics" || dn_low == "data" || dn_low == "examples" ||
                dn_low == "third_party" || dn_low == "vendor" || dn_low == "external") {
                it.disable_recursion_pending();
            }
            continue;
        }
        std::string rel = fs::relative(it->path(), repo_root, ec).generic_string();
        if (is_benchmark_artifact_filename(dn)) {
            out.excluded_blind_paths.push_back(rel);
            continue;
        }
        // Skip auto-generated asset blobs (e.g. embedded_web.hpp) and oversized binary/data files (> 1.6 MB)
        if (dn_low == "embedded_web.hpp") continue;
        auto fsz = fs::file_size(it->path(), ec);
        if (!ec && fsz > 1600000) continue;

        // Skip unit test, offline helper, & demo fixture trees in primary production slice manifests
        std::string low_rel = to_lower_ascii(rel);
        bool is_test_or_demo = (low_rel.find("src/test/") != std::string::npos ||
                                low_rel.find("tests/") == 0 ||
                                low_rel.find("test/") == 0 ||
                                low_rel.find("tools/") == 0 ||
                                low_rel.find("scripts/") == 0 ||
                                low_rel.find("demo-e2e/") == 0 ||
                                low_rel.find("demo/") == 0);

        std::string ext = to_lower_ascii(it->path().extension().string());
        bool is_cpp_ext = (ext == ".cpp" || ext == ".cc" || ext == ".cxx" || ext == ".c" ||
                           ext == ".hpp" || ext == ".hh" || ext == ".hxx" || ext == ".h" ||
                           ext == ".inl" || ext == ".cu" || ext == ".cuh" || ext == ".mm" || ext == ".metal");
        bool is_code_or_cfg = (is_cpp_ext ||
                               ext == ".java" || ext == ".kt" || ext == ".ts" || ext == ".tsx" ||
                               ext == ".js" || ext == ".jsx" || ext == ".mjs" || ext == ".cjs" ||
                               ext == ".html" || ext == ".htm" || ext == ".vue" || ext == ".svelte" ||
                               ext == ".py" || ext == ".go" || ext == ".cs" || ext == ".rs" ||
                               ext == ".yaml" || ext == ".yml" || ext == ".xml" || ext == ".properties" ||
                               ext == ".toml" || ext == ".cmake" || ext == ".sh" || ext == ".ps1" || ext == ".bat" || ext == ".iss" ||
                               ext == ".md" || dn == "Dockerfile" || dn_low == "cmakelists.txt" || dn_low == "makefile" ||
                               dn == ".gitignore" || ext == ".tpl" || ext == ".json");
        if (!is_code_or_cfg) continue;

        std::vector<std::string> flines;
        if (!read_all_lines_utf8(it->path(), flines)) continue;
        int nlines = (int)flines.size();
        std::string entry_label = prefix_path(rel) + " (" + std::to_string(nlines) + " lines)";

        if (ext == ".md") {
            if (!is_test_or_demo && (low_rel == "security.md" || low_rel == "rules.md" || low_rel == "docs/security.md" || low_rel == "readme.md")) {
                doc_files.push_back(entry_label);
                int doc_prio = (low_rel == "security.md" || low_rel == "docs/security.md") ? 120 : 92;
                ranked_a.push_back({doc_prio, entry_label});
            }
            continue;
        }

        if (is_test_or_demo) continue;
        if (is_cpp_ext) cpp_file_count++;

        out.total_source_files++;
        out.total_lines_of_code += nlines;

        bool is_vendored_hdr = (dn_low.rfind("stb_image", 0) == 0 || dn_low == "ggml-common.h");

        // Deploy / Build / Installer / Config / Helm / CI -> Slice D
        if (low_rel.find("helm/") == 0 || low_rel.find("config/") == 0 || low_rel.find(".github/") == 0 ||
            low_rel.find("installer/") == 0 || dn == "Dockerfile" || dn_low == "cmakelists.txt" || dn_low == "makefile" ||
            dn == "pom.xml" || dn == "build.gradle" || dn == "package.json" || dn == "Cargo.toml" || dn == "pyproject.toml" ||
            dn == ".gitignore" || ext == ".ps1" || ext == ".sh" || ext == ".bat" || ext == ".iss" ||
            dn_low == "main.cpp" || low_rel.find("configuration") != std::string::npos) {
            int d_prio = (low_rel.find("config/") == 0 || low_rel.find("helm/") == 0 || dn_low == "cmakelists.txt" ||
                          dn_low == "install.ps1" || dn_low == "install.sh" || dn_low == "main.cpp") ? 105 : 78;
            ranked_d.push_back({d_prio, entry_label});
        }

        // Scan code lines for security sinks (Polyglot: JVM/Enterprise + C++/System/Agentic/Web!)
        int hits_a = 0, hits_b = 0, hits_c = 0;
        for (int li = 0; li < nlines; ++li) {
            const std::string& ln = flines[li];
            if (ln.find("spring-boot-starter-oauth2-client") != std::string::npos ||
                ln.find("oauth2Login") != std::string::npos ||
                ln.find("urn:ietf:params:oauth:grant-type:token-exchange") != std::string::npos ||
                ln.find("OAuth2AuthorizedClient") != std::string::npos ||
                ln.find("TokenExchange") != std::string::npos) {
                bff_signal_score += 3;
            }
            if (ln.find("SameSite") != std::string::npos || ln.find("code_verifier") != std::string::npos ||
                ln.find("post_logout_redirect_uri") != std::string::npos) {
                bff_signal_score += 1;
            }

            // Slice A sinks: AuthN, AuthZ, Command/Process Execution, Sandbox/Path Authorization, JWT, OPA, API Keys
            if (ln.find("JWTClaimsSet") != std::string::npos ||
                ln.find("JWSVerificationKeySelector") != std::string::npos ||
                ln.find("authorizeRequest") != std::string::npos ||
                ln.find("processAuthorizationAccessToken") != std::string::npos ||
                ln.find("Base64.getUrlDecoder") != std::string::npos ||
                ln.find("Policy") != std::string::npos ||
                ln.find("opa") != std::string::npos ||
                ln.find("buildInput") != std::string::npos ||
                ln.find("AccessGate") != std::string::npos ||
                ln.find("isAuthorized") != std::string::npos ||
                ln.find("hashApiKey") != std::string::npos ||
                ln.find("CreateProcess") != std::string::npos ||
                ln.find("popen(") != std::string::npos ||
                ln.find("_popen(") != std::string::npos ||
                ln.find("system(") != std::string::npos ||
                ln.find("execute_system_command") != std::string::npos ||
                ln.find("validate_workspace_path") != std::string::npos ||
                ln.find("is_path_authorized") != std::string::npos ||
                ln.find("is_dir_within_or_authorized") != std::string::npos ||
                ln.find("ENABLE_UNSAFE_HOST_EXEC") != std::string::npos ||
                ln.find("g_server_exec") != std::string::npos ||
                ln.find("g_allow_file_write") != std::string::npos) {
                if (!is_vendored_hdr && slice_a_sinks.size() < 45) {
                    slice_a_sinks.push_back(prefix_path(rel) + ":" + std::to_string(li + 1) + " -> " + trim_ws(ln).substr(0, 110));
                }
                hits_a++;
            }

            // Slice B sinks: HTTP Server Routes, Path/URI Normalization, CORS, Web UI DOM/XSS/Iframe/PostMessage
            if (ln.find("getRequestURI") != std::string::npos ||
                ln.find("getRequestPath") != std::string::npos ||
                ln.find("replaceFirst") != std::string::npos ||
                ln.find("replaceAll(") != std::string::npos ||
                ln.find("normalizePathForForwarding") != std::string::npos ||
                ln.find("containsDotSegment") != std::string::npos ||
                ln.find("rejectDotSegments") != std::string::npos ||
                ln.find("isCorsEnabled") != std::string::npos ||
                ln.find("handleOptionsRequest") != std::string::npos ||
                ln.find("Access-Control-Allow-Origin") != std::string::npos ||
                ln.find("PathBlocklist") != std::string::npos ||
                ln.find("Destination") != std::string::npos ||
                ln.find("svr.Get(") != std::string::npos ||
                ln.find("svr.Post(") != std::string::npos ||
                ln.find("svr.Put(") != std::string::npos ||
                ln.find("svr.Delete(") != std::string::npos ||
                ln.find("innerHTML") != std::string::npos ||
                ln.find("srcdoc") != std::string::npos ||
                ln.find("new Function(") != std::string::npos ||
                ln.find("eval(") != std::string::npos ||
                ln.find("postMessage(") != std::string::npos) {
                if (!is_vendored_hdr && slice_b_sinks.size() < 45) {
                    slice_b_sinks.push_back(prefix_path(rel) + ":" + std::to_string(li + 1) + " -> " + trim_ws(ln).substr(0, 110));
                }
                hits_b++;
            }

            // Slice C sinks: Outbound Network/SSRF, SSL/TLS Verification, Memory/Buffer/Binary Parsers, State Stores
            if (ln.find("X509TrustManager") != std::string::npos ||
                ln.find("X509ExtendedTrustManager") != std::string::npos ||
                ln.find("SSLContext") != std::string::npos ||
                ln.find("setEndpointIdentificationAlgorithm") != std::string::npos ||
                ln.find("reloadHttpClient") != std::string::npos ||
                ln.find("isSafeUri") != std::string::npos ||
                ln.find("InetAddress.get") != std::string::npos ||
                ln.find("Hazelcast") != std::string::npos ||
                ln.find("Redis") != std::string::npos ||
                ln.find("enable_server_certificate_verification") != std::string::npos ||
                ln.find("CURLOPT_SSL_VERIFYPEER") != std::string::npos ||
                ln.find("httplib::Client") != std::string::npos ||
                ln.find("httplib::SSLClient") != std::string::npos ||
                ln.find("WinHttp") != std::string::npos ||
                ln.find("fetch_url") != std::string::npos ||
                ln.find("strcpy(") != std::string::npos ||
                ln.find("sprintf(") != std::string::npos ||
                ln.find("sscanf(") != std::string::npos ||
                ln.find("git worktree") != std::string::npos) {
                if (!is_vendored_hdr && slice_c_sinks.size() < 45) {
                    slice_c_sinks.push_back(prefix_path(rel) + ":" + std::to_string(li + 1) + " -> " + trim_ws(ln).substr(0, 110));
                }
                hits_c++;
            }
        }

        int vendored_penalty = is_vendored_hdr ? -45 : 0;
        bool added_any = false;
        if (hits_a > 0 || low_rel.find("oidc/") != std::string::npos || low_rel.find("auth") != std::string::npos ||
            low_rel.find("gateway") != std::string::npos || low_rel.find("opa") != std::string::npos ||
            low_rel.find("apikey") != std::string::npos || low_rel.find("httputils") != std::string::npos ||
            low_rel.find("tool_exec") != std::string::npos || low_rel.find("agentic") != std::string::npos ||
            low_rel.find("mcp") != std::string::npos || low_rel.find("audit") != std::string::npos) {
            int pa = 50 + std::min(30, hits_a * 4) + vendored_penalty;
            if (low_rel.find("httputils") != std::string::npos || low_rel.find("accessgate") != std::string::npos ||
                low_rel.find("opa") != std::string::npos || low_rel.find("policy") != std::string::npos ||
                low_rel.find("oauth") != std::string::npos || low_rel.find("tool_exec") != std::string::npos ||
                low_rel.find("agentic") != std::string::npos || low_rel.find("mcp_client") != std::string::npos) pa += 45;
            if (low_rel.find("gateway") != std::string::npos || low_rel.find("server.") != std::string::npos) pa += 35;
            ranked_a.push_back({pa, entry_label});
            added_any = true;
        }
        bool is_build_or_installer_script = (ext == ".bat" || ext == ".ps1" || ext == ".sh" || ext == ".iss" || low_rel.find("installer/") == 0);
        if (!is_build_or_installer_script &&
            (hits_b > 0 || low_rel.find("gateway") != std::string::npos || low_rel.find("cors") != std::string::npos ||
             low_rel.find("websocket") != std::string::npos || low_rel.find("path") != std::string::npos ||
             low_rel.find("openapi") != std::string::npos || low_rel.find("proxy") != std::string::npos ||
             low_rel.find("httputils") != std::string::npos || low_rel.find("server.") != std::string::npos ||
             low_rel.find("web_ui") != std::string::npos || low_rel.find("web/") == 0)) {
            int pb = 50 + std::min(30, hits_b * 4) + vendored_penalty;
            if (low_rel.find("websocketutils") != std::string::npos || low_rel.find("corspolicy") != std::string::npos ||
                low_rel.find("pathblocklist") != std::string::npos || low_rel.find("restgateway") != std::string::npos ||
                low_rel.find("server.") != std::string::npos || low_rel.find("web_ui") != std::string::npos ||
                low_rel == "web/script.js" || low_rel == "web/index.html") pb += 45;
            ranked_b.push_back({pb, entry_label});
            added_any = true;
        }
        if (hits_c > 0 || low_rel.find("ssl") != std::string::npos || low_rel.find("trust") != std::string::npos ||
            low_rel.find("consul") != std::string::npos || low_rel.find("hazelcast") != std::string::npos ||
            low_rel.find("store") != std::string::npos || low_rel.find("startup") != std::string::npos ||
            low_rel.find("httputils") != std::string::npos || low_rel.find("engine.") != std::string::npos ||
            low_rel.find("loader") != std::string::npos || low_rel.find("tokenizer") != std::string::npos ||
            low_rel.find("multimodal") != std::string::npos || low_rel.find("metal") != std::string::npos) {
            int pc = 50 + std::min(30, hits_c * 4) + vendored_penalty;
            if (low_rel.find("trust") != std::string::npos || low_rel.find("ssl") != std::string::npos ||
                low_rel.find("httputils") != std::string::npos || low_rel.find("hazelcast") != std::string::npos ||
                low_rel.find("tool_exec") != std::string::npos || low_rel.find("mcp_client") != std::string::npos ||
                low_rel.find("tokenizer") != std::string::npos || low_rel.find("expert_loader") != std::string::npos) pc += 40;
            ranked_c.push_back({pc, entry_label});
            added_any = true;
        }
        // Guarantee no first-party production source file under src/ is orphaned from all slices
        if (!added_any && !is_vendored_hdr && low_rel.find("src/") == 0) {
            ranked_c.push_back({35, entry_label});
        }
    }

    auto finalize_ranked = [](std::vector<RankedFile>& rf) -> std::vector<std::string> {
        std::stable_sort(rf.begin(), rf.end(), [](const RankedFile& a, const RankedFile& b) {
            return a.prio > b.prio;
        });
        std::vector<std::string> res;
        res.reserve(rf.size());
        for (auto& item : rf) res.push_back(std::move(item.label));
        return res;
    };
    std::vector<std::string> slice_a_files = finalize_ranked(ranked_a);
    std::vector<std::string> slice_b_files = finalize_ranked(ranked_b);
    std::vector<std::string> slice_c_files = finalize_ranked(ranked_c);
    std::vector<std::string> slice_d_files = finalize_ranked(ranked_d);

    out.cpp_native_detected = (cpp_file_count >= 3);
    if (out.cpp_native_detected) {
        out.detected_stacks.push_back("C++ / Native HTTP & Agentic Engine");
    }
    out.bff_or_token_service_detected = (!out.cpp_native_detected && bff_signal_score >= 3);
    if (out.bff_or_token_service_detected) {
        out.bff_checklist_markdown = get_bff_token_service_checklist_md();
        out.detected_stacks.push_back("BFF / OAuth2 / Token-Exchange Profile");
    }

    // 3. Deterministic Config-vs-Helm Key Drift Diff
    out.helm_config_drift = compute_config_vs_helm_drift(repo_root);
    for (const auto& d : out.helm_config_drift) {
        slice_d_sinks.push_back(prefix_path(d.config_file) + " -> " + d.key_path + " = " + d.config_value + " (OMITTED from Helm templates/)");
    }

    out.slice_manifests = {
        {"A", {{"name", out.cpp_native_detected
            ? "Slice A — AuthN/AuthZ, Command Execution & Workspace Sandbox Boundaries"
            : "Slice A — AuthN, AuthZ, Token Lifecycle & Policy Docs Parity"}, {"files", slice_a_files}, {"sinks", slice_a_sinks}}},
        {"B", {{"name", out.cpp_native_detected
            ? "Slice B — HTTP Server Routes, CORS, Path Traversal & Web UI XSS/Iframe Isolation"
            : "Slice B — Routing, Path/URL Normalization & CORS Master-Switch Parity"}, {"files", slice_b_files}, {"sinks", slice_b_sinks}}},
        {"C", {{"name", out.cpp_native_detected
            ? "Slice C — Outbound SSRF/TLS, Binary/Tensor Parsers & Memory/Thread Safety"
            : "Slice C — Outbound TLS, SSRF Caller-Trace, Hot Reloads & Distributed Stores"}, {"files", slice_c_files}, {"sinks", slice_c_sinks}}},
        {"D", {{"name", out.cpp_native_detected
            ? "Slice D — Build/Installer Scripts, Credential Storage & Git History OPSEC"
            : "Slice D — Config Defaults, Helm Packaging Drift & Git History OPSEC"}, {"files", slice_d_files}, {"sinks", slice_d_sinks}}}
    };

    // Build human + LLM readable pass0_recon.md
    std::ostringstream md;
    md << "# Pass-0 Deterministic Repository Recon\n\n";
    md << "- **Target Repository:** `" << (out.repo_rel_prefix.empty() ? repo_root.filename().string() : out.repo_rel_prefix) << "`";
    if (!out.checked_out_ref.empty()) md << " (branch/ref: `" << out.checked_out_ref << "`)";
    md << "\n";
    md << "- **Production Files Indexed:** " << out.total_source_files << " (" << out.total_lines_of_code << " LOC)\n";
    if (out.git_present) {
        md << "- **Git HEAD:** `" << out.head_sha << "` ("
           << (out.git_historical_checkout ? "historical detached checkout — history scan scoped to `HEAD` ancestry" : "branch tip — history scan across `--all` refs")
           << ")\n";
    }
    if (out.cpp_native_detected) {
        md << "- **Domain Skill Activated:** C++ / Native HTTP Server, Agentic Tooling & Web UI Security Checklist\n";
    } else if (out.bff_or_token_service_detected) {
        md << "- **Domain Skill Activated:** OAuth2 BFF & Federation Token-Service Security Checklist\n";
    }
    if (!out.git_hits.empty()) {
        md << "\n## Pass-0 Git History Forensics Hits (" << out.git_hits.size() << " candidate commit(s))\n";
        for (const auto& gh : out.git_hits) {
            md << "- `" << gh.sha << "` (" << gh.match_kind << "): " << gh.subject << " — *" << gh.detail << "*\n";
        }
    }
    if (!out.helm_config_drift.empty()) {
        md << "\n## Pass-0 Deterministic Config-vs-Helm Key Drift (" << out.helm_config_drift.size() << " security/limit key(s) omitted in Helm)\n";
        for (const auto& di : out.helm_config_drift) {
            md << "- `" << di.key_path << "` (default `" << di.config_value << "` at `" << prefix_path(di.config_file) << "`) -> **OMITTED from `helm/**/templates/`**\n";
        }
    }

    out.recon_markdown = md.str();
    out.ok = true;

    // Persist pass0_recon.md and pass0_recon.json
    {
        std::ofstream mdf(audit_dir / "pass0_recon.md", std::ios::binary | std::ios::trunc);
        mdf.write(out.recon_markdown.data(), (std::streamsize)out.recon_markdown.size());

        json pj = {
            {"ok", true},
            {"session_id", out.session_id},
            {"repo_root_abs", out.repo_root_abs},
            {"repo_rel_prefix", out.repo_rel_prefix},
            {"checked_out_ref", out.checked_out_ref},
            {"prod_grep_scope", out.prod_grep_scope},
            {"head_sha", out.head_sha},
            {"git_present", out.git_present},
            {"git_historical_checkout", out.git_historical_checkout},
            {"bff_or_token_service_detected", out.bff_or_token_service_detected},
            {"cpp_native_detected", out.cpp_native_detected},
            {"total_source_files", out.total_source_files},
            {"total_lines_of_code", out.total_lines_of_code},
            {"slice_manifests", out.slice_manifests},
            {"recon_markdown", out.recon_markdown}
        };
        json gh_arr = json::array();
        for (const auto& gh : out.git_hits) {
            gh_arr.push_back({{"sha", gh.sha}, {"subject", gh.subject}, {"kind", gh.match_kind}, {"detail", gh.detail}});
        }
        pj["git_hits"] = gh_arr;
        json dr_arr = json::array();
        for (const auto& di : out.helm_config_drift) {
            dr_arr.push_back({{"key_path", di.key_path}, {"config_value", di.config_value}, {"config_file", di.config_file}, {"note", di.note}});
        }
        pj["helm_config_drift"] = dr_arr;

        std::ofstream jf(audit_dir / "pass0_recon.json", std::ios::binary | std::ios::trunc);
        std::string s = pj.dump(2, ' ', false, json::error_handler_t::replace);
        jf.write(s.data(), (std::streamsize)s.size());
    }

    return out;
}

// ════════════════════════════════════════════════════════════════════════════════
//  Upgrade 4: 4-Slice Vertical Map-Reduce Prompt Builders
// ════════════════════════════════════════════════════════════════════════════════

json build_slice_prompts_json(const std::string& session_id, const Pass0ReconResult& recon) {
    if (!recon.ok) return json::array();

    auto format_list = [](const json& arr, size_t max_items) -> std::string {
        if (!arr.is_array() || arr.empty()) return "  (none indexed)\n";
        std::ostringstream oss;
        size_t lim = std::min(max_items, arr.size());
        for (size_t i = 0; i < lim; ++i) {
            oss << "  - " << arr[i].get<std::string>() << "\n";
        }
        if (arr.size() > lim) oss << "  - ... (" << (arr.size() - lim) << " more)\n";
        return oss.str();
    };

    const std::string grep_scope = recon.prod_grep_scope.empty() ? "src/" : recon.prod_grep_scope;

    std::string extra_audit_tools_doc =
        "### Additional Audit Ledger Tools Available in `<tool_call>`:\n"
        "- `record_finding`: `{\"name\": \"record_finding\", \"arguments\": {\"file\": \"<rel_path>\", \"start_line\": 10, \"end_line\": 25, \"additional_locations\": [{\"file\": \"...\", \"start_line\": 1, \"end_line\": 5}], \"git_commit_sha\": \"\", \"severity\": \"Critical|High|Medium|Low|Info\", \"title\": \"...\", \"cwe\": \"CWE-...\", \"applicability\": \"...\", \"caller_trace\": \"...\", \"attack_mechanics\": \"...\", \"remediation\": \"...\"}}`\n"
        "- `record_ruled_out`: `{\"name\": \"record_ruled_out\", \"arguments\": {\"area\": \"...\", \"file\": \"<rel_path>\", \"start_line\": 1, \"end_line\": 10, \"reason\": \"...\"}}`\n\n";

    std::string common_rules =
        extra_audit_tools_doc +
        "MANDATORY V2 AUDIT SLICE EXECUTION RULES:\n"
        "1. Read actual source implementations with `read_file` — BATCH 2 to 4 `read_file` calls per round! For files <= 600 lines, read 220–300 lines per chunk (`start_line=1, end_line=260` then `261..560`). For large files (> 800 lines, e.g. multi-thousand-line `.cpp`/`.hpp`/`.js` files), use the Pass-0 `file:line` sink pointers above or `execute_command` with `grep -n` to jump directly to security-critical functions with targeted `read_file(path, start_line, end_line)` windows (`150–260` lines per read) instead of reading sequentially from line 1! NEVER guess what a helper function/method does from its name.\n"
        "2. MANDATORY CALLER-TRACE RULE: Before recording ANY bug in a helper/utility function or class, run `execute_command` with `grep -rn` across `" + grep_scope + "` to list every production caller. If 0 production callers exist, call `record_ruled_out` (dead code) and NEVER invent callers or HTTP headers!\n"
        "3. ENGINE-OWNED PERSISTENCE: The moment you verify a real vulnerability (while exact line numbers are right in front of you), IMMEDIATELY call `record_finding(...)` in your very next tool call (you may emit multiple `<tool_call>` blocks in the same response, e.g. `record_finding` + next `read_file`)! Do NOT wait until the end of the slice — your KV cache will be wiped cleanly after this slice, and ONLY findings saved via `record_finding(...)` survive into the final report!\n"
        "4. Also call `record_ruled_out(...)` for important security controls you verified as safe (e.g. strict path canonicalization, disabled host exec defaults, hashed credentials, dead-code helpers).\n"
        "5. Once every confirmed vulnerability and verified safe control in this slice is locked via `record_finding` / `record_ruled_out`, reply `SLICE_CLEAN` with a brief 3-bullet slice completion summary (do NOT write the full report).\n";

    const bool is_external_repo_prefix =
        !recon.repo_rel_prefix.empty() &&
        (recon.repo_rel_prefix.find(':') != std::string::npos || recon.repo_rel_prefix.front() == '/');
    std::string repo_cd_hint = recon.repo_rel_prefix.empty()
        ? "Repository is at workspace root `.`."
        : (is_external_repo_prefix
            ? ("Target repository is at external directory `" + recon.repo_rel_prefix + "` (prefix `read_file` paths with `" + recon.repo_rel_prefix + "/...` and start `execute_command` with `cd \"" + recon.repo_rel_prefix + "\" && ...`).")
            : ("Repository is in subdirectory `" + recon.repo_rel_prefix + "/` (prefix `read_file` paths with `" + recon.repo_rel_prefix + "/...` and `cd " + recon.repo_rel_prefix + "` in `execute_command`)."));

    auto make_slice_prompt = [&](const std::string& key, const std::string& checklist) -> std::string {
        const auto& sm = recon.slice_manifests[key];
        std::ostringstream p;
        p << "<audit_slice id=\"" << key << "\">\n";
        p << "## " << sm.value("name", "Audit Slice " + key) << "\n";
        p << repo_cd_hint << "\n\n";
        p << "### Priority Files in Scope for Slice " << key << ":\n" << format_list(sm["files"], 45) << "\n";
        p << "### Pass-0 Security Sink Hits (`file:line`) for Slice " << key << ":\n" << format_list(sm["sinks"], 40) << "\n";
        p << "### Mandatory Verification Checklist for Slice " << key << ":\n" << checklist << "\n";
        if ((key == "A" || key == "B") && recon.bff_or_token_service_detected) {
            p << "\n" << recon.bff_checklist_markdown << "\n";
        }
        p << "\n" << common_rules << "</audit_slice>";
        return p.str();
    };

    std::string check_a, check_b, check_c;
    std::ostringstream check_d;

    if (recon.cpp_native_detected) {
        check_a =
            "- Inspect `README.md` / `RULES.md` / `SECURITY.md` first for documented security & sandboxing guarantees, then jump directly to the Pass-0 `file:line` sinks in `src/`!\n"
            "- **HTTP API Authentication & Bind Exposure:** Check default server bind address (`0.0.0.0` vs `127.0.0.1`) and verify whether sensitive HTTP endpoints (`/v1/*`, `/api/settings/*`, `/api/mcp/*`, `/api/workspace/*`, `/api/audit/*`, `/api/sessions/*`) require an API key / bearer token or allow unauthenticated network callers!\n"
            "- **Command / Process Execution & MCP Spawning:** Trace `execute_system_command`, `CreateProcess`, `popen`, `system`, and MCP server registration/spawning: verify compile-time (`ENABLE_UNSAFE_HOST_EXEC`) and runtime (`--exec` / `g_server_exec`) gates, check whether any HTTP endpoint can register or spawn arbitrary commands (e.g. MCP stdio server registration!) even when `--exec` is off, and check shell/command-line argument injection!\n"
            "- **Workspace Path Sandbox & Wildcard Overrides:** Trace `validate_workspace_path`, `is_path_authorized`, `is_dir_within_or_authorized`, and callers of `read_file` / `write_file` / `edit_file`: check whether `override_workspace_root = \"*\"`, client-supplied `authorized_paths` in HTTP JSON bodies, symlinks/junctions, or case/prefix comparisons allow reading or writing arbitrary host files outside `workspace/`! Lock any confirmed bypass immediately via `record_finding`.";

        check_b =
            "- **Cross-Origin Localhost Drive-By (`CORS: *`):** Inspect `httplib::Server` routes across `server.cpp`, `agentic.cpp`, `audit_v2.cpp`, and `web_ui.cpp`: check whether `Access-Control-Allow-Origin: *` + `OPTIONS` preflight handlers allow a malicious external web page visited in the user's browser to silently invoke `http://localhost:<port>/api/...` to read workspace files, steal saved sessions/API keys, change settings, or execute tools!\n"
            "- **HTTP Route Path Traversal & Proxy/PAC Exposure:** Inspect `/api/workspace/open-file`, `/api/sessions/*`, `/api/audit/*`, `/proxy.pac`, and built-in HTTP proxy endpoints for path traversal, SSRF/open-proxy abuse, or arbitrary file disclosure.\n"
            "- **Web UI DOM XSS & Preview Iframe Escape:** Inspect `web/script.js` and `web/index.html` around `innerHTML`, markdown/tool/citation renderers, `srcdoc` / Live Preview `iframe` `sandbox` attributes (`allow-scripts` + `allow-same-origin` combinations!), and `window.addEventListener('message', ...)` origin validation.";

        check_c =
            "- **Outbound SSRF & TLS Certificate Verification:** Inspect `fetch_url`, proxy/search fetchers, and `httplib::Client` / `SSLClient` / `WinHttp` / `curl` usage: check whether `enable_server_certificate_verification(false)` disables TLS certificate validation (MITM!), and whether `fetch_url` / proxy endpoints block loopback/RFC1918/cloud-metadata (`169.254.169.254`) IPs and HTTP redirects!\n"
            "- **Binary / Model / Image / JSON Parser & Memory Safety:** Inspect `tokenizer.cpp`, `expert_loader.hpp`, `multimodal.cpp`, `image_loader.hpp`, and `engine.hpp` for unchecked integer overflows on untrusted header sizes, out-of-bounds buffer reads/writes, `memcpy` / `sscanf` bounds, and `git worktree` / PoC command construction.\n"
            "- **Thread Safety & Concurrent Server State:** Check shared global state (`g_current_system_prompt`, `g_workspace_root`, `g_cookie_jar`, KV cache / engine state) accessed concurrently across `httplib` worker threads without synchronization.";

        check_d << "- Inspect `CMakeLists.txt`, `install.ps1`, `install.sh`, `build_fast.bat`, `installer/*`, `src/main.cpp`, and `.gitignore`.\n"
                << "- **Supply Chain & Runtime Downloads:** Check installer scripts and runtime auto-downloaders (e.g. `.moecher_runtime` npm/binary downloads, CDN `<script>` tags without Subresource Integrity `integrity=...` hashes) for unpinned or unverified code execution.\n"
                << "- **Local Secret & Credential Storage:** Check how cloud API keys, OAuth tokens (`oauth_creds.json`), cookies (`cookie_jar.json`), and `server_config.json` are stored on disk (plaintext vs OS keychain / restrictive ACLs) and whether any endpoint echoes full or partial secrets back over HTTP.\n";
    } else {
        check_a =
            "- Read `SECURITY.md`, `docs/*.md` security docs, AND shared auth/token utility classes (e.g. token extraction vs cryptographic signature verification helpers) FIRST!\n"
            "- CRITICAL TRAP WARNING & IMMEDIATE LOCK RULE: Do NOT confuse a gateway/controller's own private `authorizeRequest(...)` helper or optimistic Javadoc comments with cryptographic JWT signature verification! Always read the underlying token helper body to verify whether it checks JWS signatures (`JWTProcessor` / `JwtDecoder` / `AccessGate`) or ONLY strips the raw `'Bearer '` prefix (`substring(7)`). If any network gateway/entrypoint lacks cryptographic JWT verification, call `record_finding` (Critical) IMMEDIATELY right after reading those lines — do NOT wait until the end of the slice!\n"
            "- MANDATORY SIBLING-CALLER BREADTH RULE: Never stop after finding one unverified caller! Inspect EVERY OTHER caller returned by `grep` across all sibling gateways/handlers (REST, WebSocket, SSE/MCP, WebDAV, gRPC, BFF) — specifically check whether conditional auth flags (e.g. `secured: false` / `!requiresSubscription()`) combined with OPA/policy evaluation skip signature verification and feed a raw, unverified Bearer token directly into the policy evaluator! If confirmed, lock each distinct gateway flaw immediately as a separate `record_finding`!\n"
            "- Inspect policy/OPA input builders (e.g. `buildInput(...)` / `evaluate(...)`) and compare them verbatim against documented policy schemas in `docs/*.md` (`input.path`, `input.method`, `input.token`): check for omitted request metadata or root-level JWT claim flattening (`putAll(payload)`) that can overwrite policy fields, and lock via `record_finding` citing exact documented JSON key names.\n"
            "- Check JWT `aud`/`iss`/`exp` validation in OAuth2/OIDC providers, session/ticket TTL vs token `exp`, and verify whether API key stores hash keys before lookup (if SHA-256 hashed, rule out timing attacks via `record_ruled_out`).";

        check_b =
            "- Compare exact path representations across security checks vs backend forwarding (`getRequestPath()` vs raw `getRequestURI()`, `;` URL matrix parameters, `%2F` encoded slashes, dot-segment checks vs disabled defaults).\n"
            "- Inspect path rewriting and forwarding helpers across REST and WebSocket gateways: check unescaped regex `replaceFirst(...)` / `replaceAll(...)` vs anchored literal prefix slicing, and call `record_finding` immediately when confirmed!\n"
            "- Check **CORS Master-Switch Parity** across all HTTP/WebSocket handlers and startup wiring: check whether `if (!corsEnabled) { ... return; }` is enforced before emitting CORS headers AND wired at startup. IMPORTANT: If `if (!corsEnabled)` is ALREADY enforced and wired at startup, do NOT file a false positive — record it via `record_ruled_out` as a verified safe control!\n"
            "- Check secondary routing/copy headers (`Destination`, `X-Original-URL`, `X-Forwarded-*`) and recursion/depth limit defaults.";

        check_c =
            "- Inspect custom `X509TrustManager` vs `X509ExtendedTrustManager` implementations, `SSLContext` / `SSLEngine` builders, and outbound `HttpClient` / proxy TLS settings: verify both certificate chain validation and peer hostname/SAN verification during `SSLEngine` handshakes.\n"
            "- Inspect dynamic reload callbacks (service discovery, truststore/keystore/JWKS hot-reloads): check shared `HttpClient` / SSL lifecycle and concurrent consumer hazards.\n"
            "- Inspect SSRF / URI validation helpers (e.g. `isSafeUri`, spec/webhook endpoint validators): MANDATORY — run `grep -rn` across `" + grep_scope + "` first! If a helper has 0 callers in `" + grep_scope + "`, record it via `record_ruled_out` as dead code, then inspect the LIVE outbound URL validation path (DNS-rebinding / multi-A-record / RFC1918 handling)!\n"
            "- Inspect distributed caches & session/ticket stores (Hazelcast/Redis `IMap`/cache stores and cluster config): check whether raw Bearer JWTs or secrets are stored unencrypted in cluster maps, multicast discovery defaults, and serialization filters.";

        check_d << "- Inspect standalone app config (`config/config.yaml`, `application.yml`), `helm/**/templates/configmap.yaml`, `values.yaml`, `Dockerfile`, and `.github/workflows/*`.\n"
                << "- **CONSOLIDATION RULE FOR CONFIG / HELM DRIFT:** Do NOT file 4–6 separate micro-findings on `config.yaml`! Consolidate Config-vs-Helm omitted keys and insecure defaults into **AT MOST 1–2 comprehensive findings** (e.g., 1 High finding covering unbounded request size/time DoS limits like `maxRequestSize: -1` omitted from Helm, and 1 High/Medium finding covering security enforcement flags defaulting off & omitted from `helm/**/templates/configmap.yaml`). Never guess configuration class line numbers without reading those exact lines!\n";
    }
    if (!recon.helm_config_drift.empty()) {
        check_d << "\n### Pass-0 Deterministic Config-vs-Helm Key Drift (" << recon.helm_config_drift.size() << " security/limit key(s) omitted from `helm/**/templates/`):\n";
        size_t dlim = std::min<size_t>(25, recon.helm_config_drift.size());
        for (size_t di = 0; di < dlim; ++di) {
            const auto& item = recon.helm_config_drift[di];
            std::string cfile = recon.repo_rel_prefix.empty() ? item.config_file : (recon.repo_rel_prefix + "/" + item.config_file);
            check_d << "  * `" << item.key_path << "` (default `" << item.config_value << "` at `" << cfile << "`) -> OMITTED from Helm templates\n";
        }
        if (recon.helm_config_drift.size() > dlim) {
            check_d << "  * ... (" << (recon.helm_config_drift.size() - dlim) << " more in pass0_recon.md)\n";
        }
    }
    if (!recon.git_hits.empty()) {
        check_d << "\n### Pass-0 Git History OPSEC Candidate Commits (" << recon.git_hits.size() << " commit(s)):\n"
                << "Below are the Pass-0 diff excerpts from local `.git` history (NO remote fetch needed). "
                << "IMPORTANT OPSEC RULE: Any real plaintext password/credential (e.g. random alphanumeric passwords, NOT `changeit`/`changeme`), real AWS VPC endpoint (`vpce-<hex>.<region>.vpce.amazonaws.com`, NOT synthetic `vpce-0123456789abcdef0`), internal microservice hostname, or internal tenant/infrastructure identifier committed in historical commits remains permanently exposed in `.git` history even if deleted or scrubbed in `HEAD`! "
                << "Inspect candidate commits with `git show <sha> -- <file>` via `execute_command` to get exact historical file line numbers, and IMMEDIATELY lock confirmed historical leaks via `record_finding` with `git_commit_sha: \"<sha>\"` (High severity for plaintext passwords/keys, Medium/Low for internal AWS VPC endpoints & tenant metadata):\n";
        for (const auto& gh : recon.git_hits) {
            check_d << "  * Commit `" << gh.sha << "` (" << gh.subject << "): `" << gh.detail << "`\n";
        }
    }

    return json::array({
        {{"id", "A"}, {"title", recon.slice_manifests["A"].value("name", "Slice A")}, {"max_rounds", 26}, {"prompt", make_slice_prompt("A", check_a)}},
        {{"id", "B"}, {"title", recon.slice_manifests["B"].value("name", "Slice B")}, {"max_rounds", 20}, {"prompt", make_slice_prompt("B", check_b)}},
        {{"id", "C"}, {"title", recon.slice_manifests["C"].value("name", "Slice C")}, {"max_rounds", 18}, {"prompt", make_slice_prompt("C", check_c)}},
        {{"id", "D"}, {"title", recon.slice_manifests["D"].value("name", "Slice D")}, {"max_rounds", 18}, {"prompt", make_slice_prompt("D", check_d.str())}}
    });
}

// ════════════════════════════════════════════════════════════════════════════════
//  Upgrade 5: Deduplication, Clean-KV Hostile-Maintainer Critic & Sandbox PoC
// ════════════════════════════════════════════════════════════════════════════════

json deduplicate_findings_ledger(const std::string& session_id) {
    std::lock_guard<std::mutex> lock(g_audit_mutex);
    fs::path audit_dir = get_audit_session_dir(session_id);
    auto items = load_findings_ledger_unlocked(audit_dir);
    size_t before_cnt = items.size();
    if (items.size() <= 1) {
        return {{"ok", true}, {"before_count", before_cnt}, {"after_count", before_cnt}, {"findings", json::array()}};
    }

    // Sort highest severity first so primary record keeps highest verified severity
    std::stable_sort(items.begin(), items.end(), [](const AuditFindingRecord& a, const AuditFindingRecord& b) {
        return severity_rank(a.severity) < severity_rank(b.severity);
    });

    auto word_tokens = [](const std::string& s) -> std::unordered_set<std::string> {
        std::unordered_set<std::string> toks;
        std::string cur;
        for (char c : to_lower_ascii(s)) {
            if (std::isalnum((unsigned char)c)) cur.push_back(c);
            else {
                if (cur.size() >= 4) toks.insert(cur);
                cur.clear();
            }
        }
        if (cur.size() >= 4) toks.insert(cur);
        return toks;
    };

    auto push_unique_additional_loc = [](AuditFindingRecord& dst, const CodeLocation& loc) {
        auto overlaps_65 = [](int s1, int e1, int s2, int e2) -> bool {
            int os = std::max(s1, s2);
            int oe = std::min(e1, e2);
            if (oe < os) return (std::abs(s1 - s2) <= 3 && std::abs(e1 - e2) <= 3);
            int ov = oe - os + 1;
            int min_len = std::max(1, std::min(e1 - s1 + 1, e2 - s2 + 1));
            return ((double)ov / (double)min_len) >= 0.65;
        };
        if (loc.file == dst.file && overlaps_65(loc.start_line, loc.end_line, dst.start_line, dst.end_line)) {
            return;
        }
        for (const auto& ex : dst.additional_locations) {
            if (ex.file == loc.file && overlaps_65(ex.start_line, ex.end_line, loc.start_line, loc.end_line)) {
                return;
            }
        }
        dst.additional_locations.push_back(loc);
    };

    std::vector<AuditFindingRecord> merged;
    for (const auto& cand : items) {
        bool absorbed = false;
        auto cand_toks = word_tokens(cand.title);
        for (auto& m : merged) {
            if (m.file != cand.file || m.git_commit_sha != cand.git_commit_sha) continue;
            std::string low_cf = to_lower_ascii(cand.file);
            bool is_cfg_file = (low_cf.find(".yaml") != std::string::npos ||
                                low_cf.find(".yml") != std::string::npos ||
                                low_cf.find(".properties") != std::string::npos ||
                                low_cf.find(".json") != std::string::npos);
            auto m_toks = word_tokens(m.title);
            size_t shared = 0;
            for (const auto& wt : cand_toks) if (m_toks.count(wt)) shared++;
            double jaccard = (cand_toks.empty() && m_toks.empty()) ? 0.0 :
                             (double)shared / (double)std::max<size_t>(1, std::min(cand_toks.size(), m_toks.size()));

            bool distinct_cwe = (!trim_ws(m.cwe).empty() && !trim_ws(cand.cwe).empty() &&
                                 to_lower_ascii(trim_ws(m.cwe)) != to_lower_ascii(trim_ws(cand.cwe)));
            bool line_overlap = (cand.git_commit_sha.empty()) && !is_cfg_file &&
                                (cand.start_line <= m.end_line + 15 && cand.end_line >= m.start_line - 15) &&
                                !(distinct_cwe && jaccard < 0.30);

            auto is_unverified_tok_desc = [](const std::string& t) -> bool {
                std::string l = to_lower_ascii(t);
                bool has_tok = (l.find("jwt") != std::string::npos || l.find("bearer") != std::string::npos || l.find("token") != std::string::npos);
                bool has_unver = (l.find("unverified") != std::string::npos || l.find("no jwt") != std::string::npos ||
                                  l.find("no signature") != std::string::npos || l.find("skips jwt") != std::string::npos ||
                                  l.find("raw bearer") != std::string::npos);
                return has_tok && has_unver;
            };
            bool same_file_unverified_token = (cand.git_commit_sha.empty()) && !is_cfg_file &&
                is_unverified_tok_desc(m.title + " " + m.attack_mechanics) &&
                is_unverified_tok_desc(cand.title + " " + cand.attack_mechanics);

            // Two findings citing the exact same historical Git commit SHA and file (e.g. two abc1234 config.yaml entries)
            // always describe the same historical diff leak and must merge deterministically.
            bool same_git_commit_file = !cand.git_commit_sha.empty() &&
                                        (m.git_commit_sha == cand.git_commit_sha) &&
                                        (m.file == cand.file);

            // Consolidate fragmented Helm/Config drift entries on the same YAML/manifest file by topic bucket
            auto cfg_drift_bucket = [](const std::string& t) -> int {
                std::string l = to_lower_ascii(t);
                bool has_sec_flags =
                    l.find("enforceorigincheck") != std::string::npos ||
                    l.find("rejectdotsegments") != std::string::npos ||
                    l.find("allowqueryparametertoken") != std::string::npos ||
                    l.find("peertlsname") != std::string::npos ||
                    l.find("admin.mcp") != std::string::npos ||
                    l.find("security-enforcement") != std::string::npos ||
                    l.find("enforcement flag") != std::string::npos ||
                    l.find("enforcement key") != std::string::npos;
                if (has_sec_flags) return 2;
                bool has_limits =
                    l.find("maxrequestsize") != std::string::npos ||
                    l.find("maxrequesttime") != std::string::npos ||
                    l.find("unbounded request") != std::string::npos;
                if (has_limits) return 1;
                return 0;
            };
            int b_m = (is_cfg_file && cand.git_commit_sha.empty()) ? cfg_drift_bucket(m.title + " " + m.attack_mechanics) : 0;
            int b_cand = (is_cfg_file && cand.git_commit_sha.empty()) ? cfg_drift_bucket(cand.title + " " + cand.attack_mechanics) : 0;
            bool same_cfg_topic = (b_m > 0 && b_m == b_cand);
            double jacc_thresh = is_cfg_file ? 0.42 : 0.55;

            if (line_overlap || jaccard >= jacc_thresh || same_file_unverified_token || same_git_commit_file || same_cfg_topic) {
                if (cand.git_commit_sha.empty() && (cand.start_line != m.start_line || cand.end_line != m.end_line)) {
                    push_unique_additional_loc(m, {cand.file, cand.start_line, cand.end_line, cand.verbatim_code});
                }
                for (const auto& al : cand.additional_locations) {
                    push_unique_additional_loc(m, al);
                }
                if (cand.git_commit_sha.empty() && cand.attack_mechanics.size() > m.attack_mechanics.size()) {
                    m.attack_mechanics += "\n\nAdditional path (" + cand.file + "#L" + std::to_string(cand.start_line) + "): " + cand.attack_mechanics;
                } else if (!cand.git_commit_sha.empty() && cand.attack_mechanics.size() > m.attack_mechanics.size()) {
                    m.attack_mechanics = cand.attack_mechanics;
                }
                absorbed = true;
                break;
            }
        }
        if (!absorbed) merged.push_back(cand);
    }

    for (size_t i = 0; i < merged.size(); ++i) {
        std::ostringstream id_ss;
        id_ss << "FINDING-" << std::setw(3) << std::setfill('0') << (i + 1);
        merged[i].id = id_ss.str();
    }
    save_findings_ledger_unlocked(audit_dir, merged);

    json arr = json::array();
    for (const auto& f : merged) arr.push_back(finding_to_json(f));
    return {{"ok", true}, {"before_count", before_cnt}, {"after_count", merged.size()}, {"findings", arr}};
}

json build_critic_context_for_finding(const std::string& session_id, const std::string& finding_id) {
    std::lock_guard<std::mutex> lock(g_audit_mutex);
    fs::path audit_dir = get_audit_session_dir(session_id);
    fs::path repo_root = resolve_audit_repo_root_unlocked(session_id);
    auto items = load_findings_ledger_unlocked(audit_dir);

    const AuditFindingRecord* target = nullptr;
    for (const auto& it : items) {
        if ((!it.fingerprint.empty() && it.fingerprint == finding_id) || it.id == finding_id) {
            target = &it;
            break;
        }
    }
    if (!target) return {{"ok", false}, {"error", "Finding not found: " + finding_id}};

    // Read expanded context (±35 lines) + Deterministic Whole-File Executable Fact Sheet from disk
    std::string expanded_code = target->verbatim_code;
    std::string grep_callers;
    std::string whole_file_facts;
    if (target->git_commit_sha.empty()) {
        fs::path f_abs;
        std::string f_rel;
        if (resolve_file_in_repo(repo_root, target->file, f_abs, f_rel)) {
            std::vector<std::string> lines;
            if (read_all_lines_utf8(f_abs, lines) && !lines.empty()) {
                int s = std::max(1, target->start_line - 35);
                int e = std::min((int)lines.size(), target->end_line + 35);
                std::ostringstream oss;
                for (int ln = s; ln <= e; ++ln) {
                    oss << ln << ": " << lines[ln - 1] << "\n";
                }
                expanded_code = oss.str();

                std::string f_ext = to_lower_ascii(f_abs.extension().string());
                bool is_cpp_f = (f_ext == ".cpp" || f_ext == ".cc" || f_ext == ".hpp" || f_ext == ".h" || f_ext == ".c" || f_ext == ".cu" || f_ext == ".inl");
                if (is_cpp_f || f_ext == ".java" || f_ext == ".kt" || f_ext == ".ts" || f_ext == ".tsx" ||
                    f_ext == ".js" || f_ext == ".py" || f_ext == ".go" || f_ext == ".cs" || f_ext == ".rs") {
                    struct SymTrack { const char* label; const char* needle; std::vector<int> lns; };
                    std::vector<SymTrack> tracks = is_cpp_f
                        ? std::vector<SymTrack>{
                            {"validate_workspace_path(", "validate_workspace_path(", {}},
                            {"is_path_authorized(", "is_path_authorized(", {}},
                            {"is_dir_within_or_authorized(", "is_dir_within_or_authorized(", {}},
                            {"ENABLE_UNSAFE_HOST_EXEC", "enable_unsafe_host_exec", {}},
                            {"g_server_exec", "g_server_exec", {}},
                            {"enable_server_certificate_verification(", "enable_server_certificate_verification(", {}},
                            {"Authorization", "authorization", {}}
                          }
                        : std::vector<SymTrack>{
                            {"AccessGate", "accessgate", {}},
                            {"JWTProcessor", "jwtprocessor", {}},
                            {"httpUtils.authorizeRequest(", "httputils.authorizerequest(", {}},
                            {"httpUtils.isAuthorized(", "httputils.isauthorized(", {}},
                            {"httpUtils.isTokenValid(", "httputils.istokenvalid(", {}},
                            {"JwtDecoder", "jwtdecoder", {}},
                            {"processAuthorizationAccessToken(", "processauthorizationaccesstoken(", {}},
                            {"Policy.evaluate(", ".evaluate(", {}}
                          };
                    std::vector<std::string> active_guards;
                    bool in_block_comment = false;
                    for (int ln = 1; ln <= (int)lines.size(); ++ln) {
                        std::string tln = trim_ws(lines[ln - 1]);
                        if (in_block_comment) {
                            if (tln.find("*/") != std::string::npos) in_block_comment = false;
                            continue;
                        }
                        if (tln.rfind("/*", 0) == 0) {
                            if (tln.find("*/") == std::string::npos) in_block_comment = true;
                            continue;
                        }
                        if (tln.empty() || tln.rfind("//", 0) == 0 || tln.rfind("*", 0) == 0 ||
                            tln.rfind("import ", 0) == 0 || tln.rfind("package ", 0) == 0) {
                            continue;
                        }
                        std::string low_exec = to_lower_ascii(tln);
                        for (auto& tr : tracks) {
                            if (low_exec.find(tr.needle) != std::string::npos && tr.lns.size() < 8) {
                                tr.lns.push_back(ln);
                            }
                        }
                        if (ln >= target->start_line && ln <= target->end_line &&
                            (low_exec.rfind("if (", 0) == 0 || low_exec.rfind("if(", 0) == 0)) {
                            bool has_ret = (low_exec.find("return") != std::string::npos);
                            for (int k = ln + 1; !has_ret && k <= std::min((int)lines.size(), ln + 6); ++k) {
                                std::string kt = to_lower_ascii(trim_ws(lines[k - 1]));
                                if (kt == "return;" || kt.rfind("return ", 0) == 0) has_ret = true;
                            }
                            if (has_ret && active_guards.size() < 5) {
                                active_guards.push_back("L" + std::to_string(ln) + ": " + tln.substr(0, 100));
                            }
                        }
                    }
                    std::ostringstream fss;
                    fss << "- Total lines in `" << f_rel << "`: " << lines.size() << " (comments & imports excluded below)\n";
                    for (const auto& tr : tracks) {
                        fss << "- Executable occurrences of `" << tr.label << "`: **" << tr.lns.size() << "**";
                        if (!tr.lns.empty()) {
                            fss << " (at line(s): ";
                            for (size_t li = 0; li < tr.lns.size(); ++li) {
                                if (li > 0) fss << ", ";
                                fss << tr.lns[li];
                            }
                            fss << ")";
                        }
                        fss << "\n";
                    }
                    if (!active_guards.empty()) {
                        fss << "- Active early-return `if (...)` guards inside cited range (`L"
                            << target->start_line << "-L" << target->end_line << "`):\n";
                        for (const auto& g : active_guards) fss << "  * `" << g << "`\n";
                    }
                    whole_file_facts = fss.str();
                }
            }
            std::string stem = f_abs.stem().string();
            if (!stem.empty()) {
                grep_callers = run_process_capture("git grep -in \"" + stem + "\" -- src/", repo_root.string(), 5000, 4500, nullptr);
            }
        }
    }

    // Expand additional_locations (±22 lines from disk) so Critic sees full helper methods (e.g. PathBlocklist.canonicalSegments L142-L175)
    std::string expanded_additional_locs;
    if (target->git_commit_sha.empty() && !target->additional_locations.empty()) {
        std::ostringstream al_ss;
        size_t max_al = std::min<size_t>(3, target->additional_locations.size());
        for (size_t ai = 0; ai < max_al; ++ai) {
            const auto& al = target->additional_locations[ai];
            fs::path a_abs;
            std::string a_rel;
            std::vector<std::string> alines;
            if (resolve_file_in_repo(repo_root, al.file, a_abs, a_rel) && read_all_lines_utf8(a_abs, alines) && !alines.empty()) {
                int as_ln = std::max(1, al.start_line - 22);
                int ae_ln = std::min((int)alines.size(), al.end_line + 25);
                al_ss << "#### Expanded Additional Location (`" << a_rel << "#L" << as_ln << "-L" << ae_ln << "`)\n```text\n";
                for (int ln = as_ln; ln <= ae_ln; ++ln) {
                    al_ss << ln << ": " << alines[ln - 1] << "\n";
                }
                al_ss << "```\n\n";
            }
        }
        expanded_additional_locs = al_ss.str();
    }

    std::string security_md_excerpt;
    std::error_code ec;
    if (fs::exists(repo_root / "SECURITY.md", ec)) {
        std::ifstream sm(repo_root / "SECURITY.md", std::ios::binary);
        security_md_excerpt.assign((std::istreambuf_iterator<char>(sm)), std::istreambuf_iterator<char>());
        if (security_md_excerpt.size() > 2200) security_md_excerpt.resize(2200);
    }

    // Auto-attach referenced repository docs (e.g. docs/security.md for OPA/policy input schema drift)
    // even when Slice A forgot to pass docs/security.md in additional_locations!
    std::string referenced_docs_excerpt;
    {
        std::string all_txt_low = to_lower_ascii(target->file + " " + target->title + " " + target->attack_mechanics + " " + target->applicability + " " + target->remediation);
        std::vector<std::string> doc_candidates;
        static const std::regex re_md_ref(R"(([A-Za-z0-9_./-]+\.md)\b)");
        std::string all_txt_raw = target->title + " " + target->attack_mechanics + " " + target->applicability + " " + target->remediation;
        for (std::sregex_iterator it_d(all_txt_raw.begin(), all_txt_raw.end(), re_md_ref), end_d; it_d != end_d; ++it_d) {
            std::string md_p = (*it_d)[1].str();
            if (to_lower_ascii(md_p) != "security.md") doc_candidates.push_back(md_p);
        }
        if ((all_txt_low.find("policy") != std::string::npos || all_txt_low.find("input.path") != std::string::npos ||
             (all_txt_low.find("opa") != std::string::npos && all_txt_low.find("document") != std::string::npos)) &&
            fs::exists(repo_root / "docs/security.md", ec)) {
            doc_candidates.push_back("docs/security.md");
        }
        std::unordered_set<std::string> seen_docs;
        std::ostringstream d_ss;
        for (const auto& dc : doc_candidates) {
            fs::path d_abs;
            std::string d_rel;
            std::vector<std::string> dlines;
            if (!resolve_file_in_repo(repo_root, dc, d_abs, d_rel)) continue;
            if (!seen_docs.insert(to_lower_ascii(d_rel)).second) continue;
            if (!read_all_lines_utf8(d_abs, dlines) || dlines.empty()) continue;

            int anchor_ln = 1;
            for (int ln = 1; ln <= (int)dlines.size(); ++ln) {
                std::string dl = to_lower_ascii(dlines[ln - 1]);
                if ((all_txt_low.find("opa") != std::string::npos && (dl.find("\"input\"") != std::string::npos || dl.find("input.") != std::string::npos || dl.find("\"path\"") != std::string::npos)) ||
                    (all_txt_low.find("webdav") != std::string::npos && dl.find("webdav") != std::string::npos)) {
                    anchor_ln = ln;
                    break;
                }
            }
            int ds = std::max(1, anchor_ln - 20);
            int de = std::min((int)dlines.size(), ds + 85);
            d_ss << "### Referenced Repository Documentation (`" << d_rel << "#L" << ds << "-L" << de << "`)\n```markdown\n";
            for (int ln = ds; ln <= de; ++ln) {
                d_ss << ln << ": " << dlines[ln - 1] << "\n";
            }
            d_ss << "```\n\n";
            if (seen_docs.size() >= 2) break;
        }
        referenced_docs_excerpt = d_ss.str();
    }

    std::ostringstream prompt;
    prompt << "You are the **Hostile Senior Maintainer** of this repository reviewing candidate `" << target->id << "`.\n"
           << "Your sole job is to challenge this finding against the ACTUAL executable source code below and try to DISPROVE it if it is:\n"
           << "- Dead code with 0 production callers in `src/` / `web/`\n"
           << "- Contradicted by an active executable guard right inside `verbatim_code` + `git grep` wiring (for example, if a finding claims a method ignores `corsEnabled: false`, yet `verbatim_code` has an executable `if (!corsEnabled) { ... return; }` early-return guard AND `Startup.java` wires `setCorsEnabled(...)`, you MUST return `DISPROVE`!)\n"
           << "- Already mitigated upstream/downstream in executable code (e.g., input already SHA-256 hashed via `hashApiKey`), or explicitly placed out of scope by `SECURITY.md` trust boundaries\n"
           << "- Overstated in severity (if real but narrower in scope, use `REFINE` to calibrate severity/applicability accurately).\n\n"
           << "CRITICAL ANTI-TRAP RULES FOR CRITIC:\n"
           << "1. **NEVER trust Javadoc or code comments over Executable Code!** Developers sometimes write optimistic comments like `\"The OAuth token was validated once, at initialize\"`. If the Deterministic Whole-File Fact Sheet below shows **0** executable calls to cryptographic verifiers (`AccessGate`, `JWTProcessor`, `httpUtils.authorizeRequest`, `httpUtils.isAuthorized`, `JwtDecoder`) across the ENTIRE file, do NOT `DISPROVE` the finding based on a comment — return `KEEP`!\n"
           << "2. **Config / Helm Unbounded Defaults:** Shipping unbounded request-size/time limits (`maxRequestSize: -1`) or disabled security flags in `config.yaml` while omitting those keys from `helm/**/templates/` IS a valid security/DoS configuration finding — use `KEEP` or `REFINE` rather than `DISPROVE`.\n"
           << "3. **Historical Git Commit Leaks (`git_commit_sha` non-empty):** Plaintext passwords, secrets, certificates, or real AWS `vpce-*` endpoints committed in `.git` history remain permanently extractable by anyone who clones the repository unless history is rewritten — return `KEEP` even if removed in `HEAD`! Only `DISPROVE` obvious synthetic placeholders (`changeit`, `changeme`, `vpce-0123456789abcdef0`, `${{ secrets.* }}`).\n\n"
           << "### Candidate Finding JSON\n```json\n"
           << finding_to_json(*target).dump(2) << "\n```\n\n";
    if (!whole_file_facts.empty()) {
        prompt << "### Deterministic Whole-File Executable Fact Sheet (`" << target->file << "`)\n" << whole_file_facts << "\n";
    }
    if (!security_md_excerpt.empty()) {
        prompt << "### Repository `SECURITY.md`\n```markdown\n" << security_md_excerpt << "\n```\n\n";
    }
    if (!referenced_docs_excerpt.empty()) {
        prompt << referenced_docs_excerpt;
    }
    if (!grep_callers.empty()) {
        prompt << "### Deterministic Case-Insensitive Repository References (`git grep -in` in `src/`)\n```text\n" << grep_callers << "\n```\n\n";
    }
    if (!target->git_commit_sha.empty()) {
        prompt << "### Verbatim Historical Git Commit Diff (`commit " << target->git_commit_sha << "` — `" << target->file << "`)\n```diff\n"
               << expanded_code << "\n```\n\n";
    } else {
        prompt << "### Verbatim Disk Context (`" << target->file << "`)\n```" << infer_code_fence_lang(target->file) << "\n" << expanded_code << "\n```\n\n";
    }
    if (!expanded_additional_locs.empty()) {
        prompt << "### Expanded Corroborating / Additional Locations\n" << expanded_additional_locs;
    }
    prompt << "Also check whether `title`, `attack_mechanics`, or `remediation` misstate any exact JSON key or method name shown in `verbatim_code` / `additional_locations` (for example, saying `input.claims` when the quoted doc says `input.token`) — if so, use `REFINE` to correct the prose so it matches the verbatim quotes 100%.\n"
           << "Do NOT invoke any tools or `<tool_call>` tags. Respond ONLY with a single raw JSON object:\n"
           << "{\"verdict\": \"KEEP\" | \"REFINE\" | \"DISPROVE\", \"severity\": \"Critical|High|Medium|Low|Info\", \"title\": \"...\", \"applicability\": \"...\", \"attack_mechanics\": \"...(optional corrected text if REFINE)...\", \"remediation\": \"...(optional corrected text if REFINE)...\", \"reason\": \"concise technical justification\"}";

    return {
        {"ok", true},
        {"finding", finding_to_json(*target)},
        {"critic_prompt", prompt.str()}
    };
}

json apply_critic_verdict(const std::string& session_id, const std::string& finding_id, const json& verdict_json) {
    std::lock_guard<std::mutex> lock(g_audit_mutex);
    fs::path audit_dir = get_audit_session_dir(session_id);
    fs::path repo_root = resolve_audit_repo_root_unlocked(session_id);
    auto items = load_findings_ledger_unlocked(audit_dir);

    std::string verdict = to_lower_ascii(trim_ws(verdict_json.value("verdict", "KEEP")));
    std::string reason = trim_ws(verdict_json.value("reason", ""));

    std::vector<AuditFindingRecord> kept;
    bool found = false;
    for (auto& it : items) {
        bool matches_target = (!it.fingerprint.empty() && it.fingerprint == finding_id) || (it.id == finding_id);
        if (!matches_target) {
            kept.push_back(std::move(it));
            continue;
        }
        found = true;

        // Deterministic Historical Git-Leak Disproof Guard:
        // Never allow Critic to DISPROVE a verified historical git commit leak (non-empty git_commit_sha)
        // when verbatim_code contains a real non-placeholder credential, private key, or non-synthetic vpce-* endpoint!
        if ((verdict == "disprove" || verdict == "drop" || verdict == "reject") && !it.git_commit_sha.empty()) {
            static const std::regex re_real_git_pw(
                R"((?:password|secret)\s*[:=]\s*['"]?([A-Za-z0-9+/=._!@-]{6,}))",
                std::regex::icase
            );
            static const std::regex re_real_vpce(R"(vpce-([0-9a-f]{8,}))", std::regex::icase);
            bool has_verified_git_secret = (it.verbatim_code.find("PRIVATE KEY") != std::string::npos);
            std::smatch pm;
            std::string vc = it.verbatim_code;
            for (std::sregex_iterator it_m(vc.begin(), vc.end(), re_real_git_pw), end_m; it_m != end_m; ++it_m) {
                std::string val_low = to_lower_ascii((*it_m)[1].str());
                if (val_low != "changeit" && val_low != "changeme" && val_low != "password" &&
                    val_low != "secret" && val_low != "dummy" && val_low != "example" && val_low != "default") {
                    has_verified_git_secret = true;
                    break;
                }
            }
            if (!has_verified_git_secret && std::regex_search(vc, pm, re_real_vpce)) {
                std::string hex_id = to_lower_ascii(pm[1].str());
                if (hex_id != "0123456789abcdef0") {
                    has_verified_git_secret = true;
                }
            }
            if (has_verified_git_secret) {
                verdict = "keep";
                reason = "Deterministic Git-history verification confirmed real credential/infrastructure artifact in commit " +
                         it.git_commit_sha + " verbatim diff (remains permanently extractable from .git history even if removed in HEAD).";
            }
        }

        // Deterministic Comment-Trap Disproof Guard:
        // Never allow Critic to DISPROVE an unverified-JWT/token finding by trusting a Javadoc comment
        // ("validated elsewhere / at initialize / pre-validated") when the ENTIRE file has 0 executable
        // cryptographic token verifier calls!
        if ((verdict == "disprove" || verdict == "drop" || verdict == "reject") && it.git_commit_sha.empty()) {
            std::string desc_low = to_lower_ascii(it.title + " " + it.attack_mechanics);
            std::string reas_low = to_lower_ascii(reason);
            bool is_unverified_token_bug =
                (desc_low.find("jwt") != std::string::npos || desc_low.find("bearer") != std::string::npos || desc_low.find("signature") != std::string::npos) &&
                (desc_low.find("unverified") != std::string::npos || desc_low.find("no jwt") != std::string::npos ||
                 desc_low.find("no signature") != std::string::npos || desc_low.find("skips jwt") != std::string::npos ||
                 desc_low.find("raw bearer") != std::string::npos);
            bool claims_validated_elsewhere =
                reas_low.find("comment") != std::string::npos ||
                reas_low.find("elsewhere") != std::string::npos ||
                reas_low.find("pre-validated") != std::string::npos ||
                reas_low.find("initialize") != std::string::npos ||
                reas_low.find("already validated") != std::string::npos ||
                reas_low.find("validated once") != std::string::npos;

            if (is_unverified_token_bug && claims_validated_elsewhere) {
                fs::path f_abs;
                std::string f_rel;
                std::vector<std::string> flines;
                if (resolve_file_in_repo(repo_root, it.file, f_abs, f_rel) && read_all_lines_utf8(f_abs, flines)) {
                    int verifier_hits = 0;
                    bool in_blk = false;
                    for (const auto& raw_ln : flines) {
                        std::string tln = trim_ws(raw_ln);
                        if (in_blk) { if (tln.find("*/") != std::string::npos) in_blk = false; continue; }
                        if (tln.rfind("/*", 0) == 0) { if (tln.find("*/") == std::string::npos) in_blk = true; continue; }
                        if (tln.empty() || tln.rfind("//", 0) == 0 || tln.rfind("*", 0) == 0 || tln.rfind("import ", 0) == 0) continue;
                        std::string ll = to_lower_ascii(tln);
                        if (ll.find("accessgate") != std::string::npos ||
                            ll.find("jwtprocessor") != std::string::npos ||
                            ll.find("httputils.authorizerequest(") != std::string::npos ||
                            ll.find("httputils.isauthorized(") != std::string::npos ||
                            ll.find("httputils.istokenvalid(") != std::string::npos ||
                            ll.find("jwtdecoder") != std::string::npos) {
                            verifier_hits++;
                        }
                    }
                    if (verifier_hits == 0) {
                        verdict = "keep";
                        reason = "Deterministic whole-file verification confirmed 0 cryptographic token verifier calls exist in '" + f_rel + "' (overriding comment-based disproof).";
                    }
                }
            }
        }

        if (verdict == "disprove" || verdict == "drop" || verdict == "reject") {
            AuditRuledOutRecord ro;
            ro.area = it.title;
            ro.file = it.file;
            ro.start_line = it.start_line;
            ro.end_line = it.end_line;
            ro.reason = reason.empty() ? "Disproved by Hostile-Maintainer Critic pass." : reason;
            ro.source = "critic";
            append_ruled_out_unlocked(audit_dir, ro);
        } else {
            if (verdict == "refine" || verdict == "modify") {
                if (verdict_json.contains("severity") && verdict_json["severity"].is_string()) {
                    it.severity = normalize_severity(verdict_json["severity"].get<std::string>());
                }
                if (verdict_json.contains("title") && verdict_json["title"].is_string() && !trim_ws(verdict_json["title"].get<std::string>()).empty()) {
                    it.title = trim_ws(verdict_json["title"].get<std::string>());
                }
                if (verdict_json.contains("applicability") && verdict_json["applicability"].is_string() && !trim_ws(verdict_json["applicability"].get<std::string>()).empty()) {
                    it.applicability = trim_ws(verdict_json["applicability"].get<std::string>());
                }
                if (verdict_json.contains("attack_mechanics") && verdict_json["attack_mechanics"].is_string() && !trim_ws(verdict_json["attack_mechanics"].get<std::string>()).empty()) {
                    it.attack_mechanics = trim_ws(verdict_json["attack_mechanics"].get<std::string>());
                }
                if (verdict_json.contains("remediation") && verdict_json["remediation"].is_string() && !trim_ws(verdict_json["remediation"].get<std::string>()).empty()) {
                    it.remediation = trim_ws(verdict_json["remediation"].get<std::string>());
                }
                it.critic_status = "refined";
            } else {
                it.critic_status = "verified";
            }
            it.critic_notes = reason;
            kept.push_back(std::move(it));
        }
    }

    // Re-sort & re-number surviving findings by severity
    std::stable_sort(kept.begin(), kept.end(), [](const AuditFindingRecord& a, const AuditFindingRecord& b) {
        return severity_rank(a.severity) < severity_rank(b.severity);
    });
    for (size_t i = 0; i < kept.size(); ++i) {
        std::ostringstream id_ss;
        id_ss << "FINDING-" << std::setw(3) << std::setfill('0') << (i + 1);
        kept[i].id = id_ss.str();
    }
    save_findings_ledger_unlocked(audit_dir, kept);

    return {{"ok", found}, {"verdict", verdict}, {"reason", reason}, {"remaining_findings", kept.size()}};
}

json prepare_poc_sandbox(const std::string& session_id, const std::string& finding_id) {
    std::lock_guard<std::mutex> lock(g_audit_mutex);
    std::string sid = sanitize_session_id(session_id);
    fs::path audit_dir = get_audit_session_dir(sid);
    fs::path repo_root = resolve_audit_repo_root_unlocked(sid);
    auto items = load_findings_ledger_unlocked(audit_dir);

    const AuditFindingRecord* target = nullptr;
    for (const auto& it : items) {
        if ((!it.fingerprint.empty() && it.fingerprint == finding_id) || it.id == finding_id) { target = &it; break; }
    }
    if (!target) return {{"ok", false}, {"error", "Finding not found"}};
    if (!target->git_commit_sha.empty()) {
        return {{"ok", false}, {"skipped", true}, {"reason", "Git history commit leak does not require runtime unit-test PoC."}};
    }

    // Detect build toolchain on host (zero mandatory dependencies per RULES.md Rule #1)
    std::error_code ec;
    std::string runner_kind;
    if (fs::exists(repo_root / "pom.xml", ec)) {
        int rc = -1;
        run_process_capture("mvn --version", repo_root.string(), 5000, 512, &rc);
        if (rc == 0) runner_kind = "maven";
        else return {{"ok", false}, {"skipped", true}, {"reason", "Maven ('mvn') not installed on host — skipping dynamic PoC execution."}};
    } else if (fs::exists(repo_root / "pyproject.toml", ec) || fs::exists(repo_root / "pytest.ini", ec)) {
        int rc = -1;
        run_process_capture("pytest --version", repo_root.string(), 5000, 512, &rc);
        if (rc == 0) runner_kind = "pytest";
        else return {{"ok", false}, {"skipped", true}, {"reason", "pytest not installed on host — skipping dynamic PoC execution."}};
    } else if (fs::exists(repo_root / "package.json", ec)) {
        int rc = -1;
        run_process_capture("npm --version", repo_root.string(), 5000, 512, &rc);
        if (rc == 0) runner_kind = "npm";
        else return {{"ok", false}, {"skipped", true}, {"reason", "npm not installed on host — skipping dynamic PoC execution."}};
    } else {
        return {{"ok", false}, {"skipped", true}, {"reason", "Unsupported project build system for automated PoC sandbox."}};
    }

    fs::path wt_base = fs::path(".moecher_runtime") / "poc_worktrees";
    fs::create_directories(wt_base, ec);
    fs::path wt_dir = fs::absolute(wt_base / sid);
    if (!fs::exists(wt_dir, ec)) {
        int wrc = -1;
        run_process_capture("git worktree add --detach \"" + wt_dir.string() + "\" HEAD", repo_root.string(), 20000, 4096, &wrc);
        if (wrc != 0 || !fs::exists(wt_dir, ec)) {
            return {{"ok", false}, {"skipped", true}, {"reason", "Could not create disposable git worktree for PoC verification."}};
        }
    }

    std::ostringstream poc_prompt;
    poc_prompt << "Write a minimal, self-contained unit test for `" << runner_kind << "` that dynamically reproduces `"
               << target->id << ": " << target->title << "` against `" << target->file << "`.\n"
               << "Verbatim target code:\n```java\n" << target->verbatim_code << "\n```\n\n"
               << "Respond ONLY with a single JSON object:\n"
               << "{\"test_rel_path\": \"src/test/...\", \"test_selector\": \"ClassName\", \"test_code\": \"full source code of test\"}";

    return {
        {"ok", true},
        {"runner", runner_kind},
        {"worktree_dir", wt_dir.generic_string()},
        {"poc_prompt", poc_prompt.str()}
    };
}

json execute_poc_test_in_sandbox(
    const std::string& session_id,
    const std::string& finding_id,
    const std::string& test_rel_path,
    const std::string& test_code,
    const std::string& test_target_selector)
{
    std::lock_guard<std::mutex> lock(g_audit_mutex);
    std::string sid = sanitize_session_id(session_id);
    fs::path audit_dir = get_audit_session_dir(sid);
    fs::path wt_dir = fs::absolute(fs::path(".moecher_runtime") / "poc_worktrees" / sid);
    std::error_code ec;
    if (!fs::exists(wt_dir, ec)) {
        return {{"ok", false}, {"error", "PoC worktree not initialized"}};
    }

    std::string clean_rel = test_rel_path;
    for (char& c : clean_rel) if (c == '\\') c = '/';
    if (clean_rel.empty() || clean_rel.find("..") != std::string::npos) {
        return {{"ok", false}, {"error", "Invalid relative test path"}};
    }

    fs::path test_abs = wt_dir / clean_rel;
    fs::create_directories(test_abs.parent_path(), ec);
    {
        std::ofstream out(test_abs, std::ios::binary | std::ios::trunc);
        out.write(test_code.data(), (std::streamsize)test_code.size());
    }

    // Sanitize selector
    std::string safe_sel;
    for (char c : test_target_selector) {
        if (std::isalnum((unsigned char)c) || c == '.' || c == '_' || c == '-') safe_sel.push_back(c);
    }

    std::string cmd;
    if (fs::exists(wt_dir / "pom.xml", ec)) {
        if (safe_sel.empty()) safe_sel = test_abs.stem().string();
        cmd = "mvn -q test -Dtest=" + safe_sel;
    } else if (fs::exists(wt_dir / "pyproject.toml", ec) || fs::exists(wt_dir / "pytest.ini", ec)) {
        cmd = "pytest -q \"" + clean_rel + "\"";
    } else {
        cmd = "npm test -- \"" + clean_rel + "\"";
    }

    int exit_code = -1;
    std::string out = run_process_capture(cmd, wt_dir.string(), 90000, 16384, &exit_code);
    fs::remove(test_abs, ec);

    bool passed = (exit_code == 0);
    if (passed) {
        auto items = load_findings_ledger_unlocked(audit_dir);
        for (auto& it : items) {
            if ((!it.fingerprint.empty() && it.fingerprint == finding_id) || it.id == finding_id) {
                it.poc_verified = true;
                it.poc_test_path = clean_rel;
                it.poc_test_code = test_code;
                it.poc_output = out.size() > 1500 ? out.substr(out.size() - 1500) : out;
                break;
            }
        }
        save_findings_ledger_unlocked(audit_dir, items);
    }

    return {
        {"ok", true},
        {"poc_passed", passed},
        {"exit_code", exit_code},
        {"output", out.size() > 2500 ? out.substr(out.size() - 2500) : out}
    };
}

void cleanup_poc_sandbox(const std::string& session_id) {
    std::lock_guard<std::mutex> lock(g_audit_mutex);
    std::string sid = sanitize_session_id(session_id);
    fs::path repo_root = resolve_audit_repo_root_unlocked(sid);
    fs::path wt_dir = fs::absolute(fs::path(".moecher_runtime") / "poc_worktrees" / sid);
    std::error_code ec;
    if (fs::exists(wt_dir, ec)) {
        run_process_capture("git worktree remove --force \"" + wt_dir.string() + "\"", repo_root.string(), 10000, 2048, nullptr);
        fs::remove_all(wt_dir, ec);
    }
}

// ════════════════════════════════════════════════════════════════════════════════
//  Upgrade 6: Deterministic Multi-Format Report Renderer (.md, .sarif, .html, .pdf)
// ════════════════════════════════════════════════════════════════════════════════

std::vector<AuditFindingRecord> load_findings_ledger(const std::string& session_id) {
    std::lock_guard<std::mutex> lock(g_audit_mutex);
    return load_findings_ledger_unlocked(get_audit_session_dir(session_id));
}

std::vector<AuditRuledOutRecord> load_ruled_out_ledger(const std::string& session_id) {
    std::lock_guard<std::mutex> lock(g_audit_mutex);
    return load_ruled_out_unlocked(get_audit_session_dir(session_id));
}

json render_audit_outputs(
    const std::string& session_id,
    const std::string& executive_summary_md,
    const std::string& remediation_roadmap_md)
{
    std::lock_guard<std::mutex> lock(g_audit_mutex);
    std::string sid = sanitize_session_id(session_id.empty() ? g_active_audit_session_id : session_id);
    fs::path audit_dir = get_audit_session_dir(sid);
    fs::path artifacts_dir = audit_dir / "artifacts";
    std::error_code ec;
    fs::create_directories(artifacts_dir, ec);

    fs::path repo_root = resolve_audit_repo_root_unlocked(sid);
    std::string repo_name = repo_root.filename().string();
    if (repo_name.empty()) repo_name = "Repository";
    std::string head_sha = get_git_head_sha(repo_root);

    auto all_findings = load_findings_ledger_unlocked(audit_dir);
    auto ruled_out = load_ruled_out_unlocked(audit_dir);

    std::stable_sort(all_findings.begin(), all_findings.end(), [](const AuditFindingRecord& a, const AuditFindingRecord& b) {
        return severity_rank(a.severity) < severity_rank(b.severity);
    });

    std::vector<AuditFindingRecord> code_findings, git_findings;
    int cnt_crit = 0, cnt_high = 0, cnt_med = 0, cnt_low = 0;
    for (const auto& f : all_findings) {
        int sr = severity_rank(f.severity);
        if (sr == 0) cnt_crit++;
        else if (sr == 1) cnt_high++;
        else if (sr == 2) cnt_med++;
        else cnt_low++;

        if (!f.git_commit_sha.empty()) git_findings.push_back(f);
        else code_findings.push_back(f);
    }

    // 1. Assemble 100% Verbatim Deterministic Markdown Report (0% LLM-generated code blocks!)
    std::ostringstream md;
    md << "# Security & OPSEC Assessment Report — `" << repo_name << "`\n\n";
    if (!head_sha.empty()) {
        md << "- **Audited Commit (`HEAD`):** `" << head_sha << "`\n";
    }
    md << "- **Confirmed Findings:** " << all_findings.size()
       << " (`" << cnt_crit << "` Critical, `" << cnt_high << "` High, `" << cnt_med << "` Medium, `" << cnt_low << "` Low/Info)\n";
    md << "- **Verified Ruled-Out / Safe Controls:** " << ruled_out.size() << "\n";
    md << "- **Evidence Integrity:** 100% byte-exact source lines sliced deterministically from disk (`findings_ledger.jsonl`)\n\n";

    md << "## Executive Summary\n\n";
    if (!trim_ws(executive_summary_md).empty()) {
        md << trim_ws(executive_summary_md) << "\n\n";
    } else {
        md << "Autonomous multi-slice security & OPSEC assessment of `" << repo_name << "` identified **"
           << code_findings.size() << "** source/configuration vulnerabilities and **"
           << git_findings.size() << "** historical Git repository exposures, while deterministically ruling out **"
           << ruled_out.size() << "** non-exploitable or already-mitigated paths.\n\n";
    }

    // Compact cell formatter for Summary Matrix tables (prevents 600-char paragraphs & unspaced comma lists
    // from blowing out Markdown UI & A4 PDF table widths; full untruncated text appears in Detailed Analysis below!)
    auto compact_table_cell = [](const std::string& raw, size_t max_len) -> std::string {
        std::string out;
        out.reserve(raw.size() + 16);
        for (size_t i = 0; i < raw.size(); ++i) {
            char c = raw[i];
            if (c == '|' || c == '\n' || c == '\r' || c == '\t') {
                if (!out.empty() && out.back() != ' ') out.push_back(' ');
                continue;
            }
            out.push_back(c);
            if (c == ',' && i + 1 < raw.size() && raw[i + 1] != ' ') {
                out.push_back(' ');
            }
        }
        out = trim_ws(out);
        if (out.size() > max_len) {
            size_t cut = out.rfind(' ', max_len);
            if (cut == std::string::npos || cut < max_len / 2) cut = max_len;
            out = trim_ws(out.substr(0, cut)) + "...";
        }
        return out;
    };

    auto compact_location_label = [](const AuditFindingRecord& f) -> std::string {
        if (!f.git_commit_sha.empty()) {
            std::string fn = fs::path(f.file).filename().string();
            return "Commit " + f.git_commit_sha.substr(0, 8) + " (" + (fn.empty() ? f.file : fn) + ")";
        }
        std::string p = f.file;
        if (p.size() > 36) {
            fs::path fp(p);
            std::string parent = fp.parent_path().filename().string();
            std::string fname = fp.filename().string();
            if (!parent.empty() && !fname.empty()) p = parent + "/" + fname;
            else if (!fname.empty()) p = fname;
        }
        return p + "#L" + std::to_string(f.start_line) + "-L" + std::to_string(f.end_line);
    };

    auto escape_html_breakable_code = [](const std::string& raw) -> std::string {
        std::string esc = escape_html_str(raw);
        std::string out;
        out.reserve(esc.size() + 32);
        for (char c : esc) {
            out.push_back(c);
            if (c == '/' || c == '.' || c == '_' || c == '-') {
                out += "<wbr>";
            }
        }
        return out;
    };

    if (!all_findings.empty()) {
        md << "## Summary Matrix\n\n";
        md << "| ID | Severity | Title | Applicability | Location |\n";
        md << "| :--- | :--- | :--- | :--- | :--- |\n";
        for (const auto& f : all_findings) {
            std::string short_loc = "`" + compact_location_label(f) + "`";
            std::string title_badge = compact_table_cell(f.title, 95) + (f.poc_verified ? " **[PoC]**" : "");
            md << "| **" << f.id << "** | **" << f.severity << "** | " << title_badge << " | "
               << compact_table_cell(f.applicability, 115) << " | " << short_loc << " |\n";
        }
        md << "\n---\n\n";
    }

    if (!code_findings.empty()) {
        md << "## Detailed Code & Configuration Vulnerability Analysis\n\n";
        for (const auto& f : code_findings) {
            md << "### " << f.id << " [" << f.severity << "] — " << f.title;
            if (!f.cwe.empty()) md << " (" << f.cwe << ")";
            if (f.poc_verified) md << " `[DYNAMICALLY VERIFIED — PoC PASSING]`";
            md << "\n\n";
            md << "- **Primary Location:** `" << f.file << "#L" << f.start_line << "-L" << f.end_line << "`";
            if (!head_sha.empty()) md << " (commit `" << head_sha.substr(0, 8) << "`)";
            md << "\n";
            if (!f.additional_locations.empty()) {
                md << "- **Additional Locations:** ";
                for (size_t i = 0; i < f.additional_locations.size(); ++i) {
                    if (i > 0) md << ", ";
                    md << "`" << f.additional_locations[i].file << "#L"
                       << f.additional_locations[i].start_line << "-L" << f.additional_locations[i].end_line << "`";
                }
                md << "\n";
            }
            md << "- **Applicability Condition:** " << f.applicability << "\n";
            md << "- **Caller / Reachability Trace:** " << f.caller_trace << "\n\n";

            md << "**Verbatim Vulnerable Code (`" << f.file << "#L" << f.start_line << "-L" << f.end_line << "`):**\n";
            md << "```" << infer_code_fence_lang(f.file) << "\n" << f.verbatim_code << "\n```\n\n";

            for (const auto& al : f.additional_locations) {
                md << "**Corroborating Code (`" << al.file << "#L" << al.start_line << "-L" << al.end_line << "`):**\n";
                md << "```" << infer_code_fence_lang(al.file) << "\n" << al.verbatim_code << "\n```\n\n";
            }

            md << "**Technical Mechanics:**\n" << f.attack_mechanics << "\n\n";
            md << "**Minimal Backward-Compatible Remediation:**\n" << f.remediation << "\n\n";

            if (f.poc_verified && !f.poc_test_code.empty()) {
                md << "<details><summary>Dynamic Sandbox PoC Regression Test (<code>" << f.poc_test_path << "</code>)</summary>\n\n";
                md << "```" << infer_code_fence_lang(f.poc_test_path) << "\n" << f.poc_test_code << "\n```\n</details>\n\n";
            }
            md << "---\n\n";
        }
    }

    if (!git_findings.empty()) {
        md << "## Git Commit History & OPSEC Forensics\n\n";
        for (const auto& f : git_findings) {
            md << "### " << f.id << " [" << f.severity << "] — " << f.title << " (Commit `" << f.git_commit_sha << "`)\n\n";
            md << "- **Historical Path:** `" << f.file << "` (scrubbed from `HEAD`, exposed in `.git` object history)\n";
            md << "- **Applicability / Exposure:** " << f.applicability << "\n\n";
            md << "**Git Commit Evidence:**\n```diff\n" << f.verbatim_code << "\n```\n\n";
            md << "**Impact & Mechanics:**\n" << f.attack_mechanics << "\n\n";
            md << "**Remediation:**\n" << f.remediation << "\n\n---\n\n";
        }
    }

    if (!ruled_out.empty()) {
        md << "## Verified Safe Controls & Ruled-Out Hypotheses\n\n";
        for (const auto& r : ruled_out) {
            md << "- **" << r.area << "** (`" << r.file << "`): " << r.reason << "\n";
        }
        md << "\n";
    }

    md << "## Prioritized Remediation Roadmap\n\n";
    if (!trim_ws(remediation_roadmap_md).empty()) {
        md << trim_ws(remediation_roadmap_md) << "\n";
    } else {
        bool has_helm = fs::exists(repo_root / "helm", ec) || fs::exists(repo_root / "charts", ec);
        bool is_cpp_native = fs::exists(repo_root / "CMakeLists.txt", ec);
        {
            fs::path p0 = audit_dir / "pass0_recon.json";
            if (fs::exists(p0, ec)) {
                try {
                    std::ifstream p0_in(p0, std::ios::binary);
                    json pj = json::parse(p0_in);
                    if (pj.value("cpp_native_detected", false)) is_cpp_native = true;
                } catch (...) {}
            }
        }
        if (is_cpp_native && !has_helm) {
            md << "1. **Phase 1 — Network Binding, CORS & Host-Execution Gateways:** Default HTTP/proxy listeners to `127.0.0.1`, enforce strict same-origin + CSRF/Bearer authentication on `/api/*` and `/v1/*`, and gate all child-process spawns behind `--allow-host-exec`.\n"
               << "2. **Phase 2 — Server-Owned Sandbox & Per-Hop Outbound SSRF Hardening:** Enforce server-side workspace path canonicalization (ignoring client-supplied sandbox flags) and validate DNS/IPs across every redirect hop in HTTP fetchers and proxies.\n"
               << "3. **Phase 3 — Secret Redaction & Regression Verification:** Mask stored API keys on `GET /api/settings/*` endpoints, restrict local config/cookie file permissions, and lock fixes with automated C++/HTTP security regression tests.\n";
        } else if (!has_helm) {
            md << "1. **Phase 1 — Immediate Perimeter, Binding & Origin Hardening:** Enforce strict authentication, same-origin CORS/CSRF protections, and least-privilege network binding across all exposed endpoints.\n"
               << "2. **Phase 2 — Core Authorization, Sandbox & Input Validation Patches:** Remediate Critical and High findings first, backed by automated security regression tests.\n"
               << "3. **Phase 3 — Secret Management & Repository Hygiene:** Redact credentials from API responses/logs, restrict configuration file permissions, and rotate + purge any secrets exposed in Git history.\n";
        } else {
            md << "1. **Phase 1 — Immediate Perimeter & Configuration Hardening (Zero Code Change):** Enable strict enforcement flags in deployment manifests and restrict internal cluster/admin ports via network policies.\n"
               << "2. **Phase 2 — Core Authentication, Policy & Gateway Parity Patches:** Apply the minimal fixes above for Critical and High findings first, backed by regression unit tests.\n"
               << "3. **Phase 3 — Repository & Packaging Hygiene:** Synchronize Helm templates with standalone configuration keys and rotate + purge any credentials exposed in Git commit history.\n";
        }
    }

    std::string final_md = md.str();
    fs::path md_path = artifacts_dir / "audit_report.md";
    {
        std::ofstream f(md_path, std::ios::binary | std::ios::trunc);
        f.write(final_md.data(), (std::streamsize)final_md.size());
    }

    // 2. Render Standards-Compliant SARIF v2.1.0 (.sarif)
    json sarif_rules = json::array();
    json sarif_results = json::array();
    for (const auto& f : all_findings) {
        std::string sarif_level = "warning";
        int sr = severity_rank(f.severity);
        if (sr <= 1) sarif_level = "error";
        else if (sr >= 3) sarif_level = "note";

        json rule_obj = {
            {"id", f.id},
            {"name", f.title},
            {"shortDescription", {{"text", f.title}}},
            {"fullDescription", {{"text", f.attack_mechanics}}},
            {"help", {{"text", f.remediation}, {"markdown", "**Remediation:**\n\n" + f.remediation}}},
            {"defaultConfiguration", {{"level", sarif_level}}},
            {"properties", {
                {"security-severity", sr == 0 ? "9.5" : (sr == 1 ? "8.0" : (sr == 2 ? "5.5" : "3.0"))},
                {"tags", f.cwe.empty() ? json::array({"security"}) : json::array({"security", f.cwe})}
            }}
        };
        sarif_rules.push_back(std::move(rule_obj));

        json related = json::array();
        for (size_t ri = 0; ri < f.additional_locations.size(); ++ri) {
            const auto& al = f.additional_locations[ri];
            related.push_back({
                {"id", (int)(ri + 1)},
                {"message", {{"text", "Corroborating code location"}}},
                {"physicalLocation", {
                    {"artifactLocation", {{"uri", al.file}, {"uriBaseId", "%SRCROOT%"}}},
                    {"region", {
                        {"startLine", std::max(1, al.start_line)},
                        {"endLine", std::max(1, al.end_line)},
                        {"snippet", {{"text", al.verbatim_code}}}
                    }}
                }}
            });
        }

        json res_obj = {
            {"ruleId", f.id},
            {"level", sarif_level},
            {"message", {{"text", "[" + f.severity + "] " + f.title + " — " + f.attack_mechanics}}},
            {"locations", json::array({{
                {"physicalLocation", {
                    {"artifactLocation", {{"uri", f.file}, {"uriBaseId", "%SRCROOT%"}}},
                    {"region", {
                        {"startLine", std::max(1, f.start_line)},
                        {"endLine", std::max(1, f.end_line)},
                        {"snippet", {{"text", f.verbatim_code}}}
                    }}
                }}
            }})},
            {"properties", {
                {"applicability", f.applicability},
                {"callerTrace", f.caller_trace},
                {"gitCommitSha", f.git_commit_sha},
                {"headSha", head_sha},
                {"pocVerified", f.poc_verified}
            }}
        };
        if (!related.empty()) res_obj["relatedLocations"] = std::move(related);
        sarif_results.push_back(std::move(res_obj));
    }

    json sarif_doc = {
        {"$schema", "https://json.schemastore.org/sarif-2.1.0.json"},
        {"version", "2.1.0"},
        {"runs", json::array({{
            {"tool", {
                {"driver", {
                    {"name", "MinnieTheMoEcher Security Audit V2"},
                    {"informationUri", "https://github.com/tinobruno/MinnieTheMoEcher"},
                    {"version", "2.0.0"},
                    {"rules", sarif_rules}
                }}
            }},
            {"versionControlProvenance", head_sha.empty() ? json::array() : json::array({{{"revisionId", head_sha}}})},
            {"results", sarif_results}
        }})}
    };
    fs::path sarif_path = artifacts_dir / "audit_report.sarif";
    {
        std::string s = sarif_doc.dump(2, ' ', false, json::error_handler_t::replace);
        std::ofstream f(sarif_path, std::ios::binary | std::ios::trunc);
        f.write(s.data(), (std::streamsize)s.size());
    }

    // 3. Render Executive Print-Ready Standalone HTML (.html) + Headless PDF (.pdf)
    std::ostringstream html;
    html << "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"UTF-8\">\n"
         << "<title>Security Assessment — " << escape_html_str(repo_name) << "</title>\n"
         << "<style>\n"
         << "@page{size:A4 portrait;margin:14mm 12mm;}\n"
         << "*{box-sizing:border-box;}\n"
         << "body{font-family:'Inter',-apple-system,Segoe UI,Roboto,sans-serif;color:#0f172a;background:#fff;max-width:920px;width:100%;margin:28px auto;padding:0 22px;line-height:1.55;font-size:13px;overflow-wrap:break-word;}\n"
         << "h1{font-size:22px;border-bottom:2px solid #0f172a;padding-bottom:8px;margin-bottom:10px;line-height:1.3;}\n"
         << "h2{font-size:17px;margin-top:24px;border-bottom:1px solid #cbd5e1;padding-bottom:5px;color:#1e293b;break-after:avoid;}\n"
         << "h3{font-size:14.5px;margin-top:0;margin-bottom:8px;color:#0f172a;line-height:1.35;break-after:avoid;}\n"
         << "p,li{overflow-wrap:anywhere;word-break:break-word;}\n"
         << "table{width:100%;max-width:100%;table-layout:fixed;border-collapse:collapse;margin:14px 0;font-size:11.5px;line-height:1.4;}\n"
         << "table.summary-matrix col.c-id{width:13.5%;}table.summary-matrix col.c-sev{width:11%;}table.summary-matrix col.c-title{width:28%;}table.summary-matrix col.c-app{width:26.5%;}table.summary-matrix col.c-loc{width:21%;}\n"
         << "table.summary-matrix td:first-child{white-space:nowrap;overflow-wrap:normal;word-break:normal;}\n"
         << "tr{break-inside:avoid;page-break-inside:avoid;}\n"
         << "th,td{border:1px solid #cbd5e1;padding:6px 8px;text-align:left;vertical-align:top;overflow-wrap:anywhere;word-break:break-word;}\n"
         << "th{background:#f1f5f9;font-weight:600;color:#1e293b;}\n"
         << "tbody tr:nth-child(even){background:#f8fafc;}\n"
         << "pre{background:#0f172a;color:#f8fafc;padding:10px 12px;border-radius:6px;max-width:100%;overflow-x:hidden;font-size:11px;line-height:1.42;white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word;margin:10px 0;}\n"
         << "code{font-family:Consolas,'Fira Code',monospace;font-size:11.5px;background:#f1f5f9;padding:1px 4px;border-radius:4px;white-space:normal;overflow-wrap:anywhere;word-break:break-word;}\n"
         << "td code{font-size:10.5px;background:#eef2f6;padding:1px 4px;display:inline;}\n"
         << "pre code{background:transparent;padding:0;color:inherit;white-space:pre-wrap;font-size:11px;}\n"
         << ".sev{display:inline-block;padding:2px 7px;border-radius:999px;font-size:10px;font-weight:700;text-transform:uppercase;white-space:nowrap;}\n"
         << ".sev-Critical{background:#fee2e2;color:#991b1b;}.sev-High{background:#ffedd5;color:#9a3412;}\n"
         << ".sev-Medium{background:#fef3c7;color:#92400e;}.sev-Low,.sev-Info{background:#e0f2fe;color:#075985;}\n"
         << ".card{border:1px solid #e2e8f0;border-radius:8px;padding:14px 16px;margin:14px 0;background:#fff;}\n"
         << "@media print{body{margin:0;padding:0;max-width:none;width:100%;font-size:11.5px;}pre{font-size:10px;padding:8px 10px;}table{font-size:10.5px;}}\n"
         << "</style></head><body>\n";
    html << "<h1>Security &amp; OPSEC Assessment Report — <code>" << escape_html_str(repo_name) << "</code></h1>\n";
    html << "<p><b>Commit:</b> <code>" << escape_html_str(head_sha.empty() ? "workspace" : head_sha)
         << "</code> &bull; <b>Findings:</b> " << all_findings.size()
         << " &bull; <b>Ruled-Out Checks:</b> " << ruled_out.size() << "</p>\n";

    html << "<h2>Summary Matrix</h2><table class=\"summary-matrix\">"
         << "<colgroup><col class=\"c-id\"><col class=\"c-sev\"><col class=\"c-title\"><col class=\"c-app\"><col class=\"c-loc\"></colgroup>"
         << "<thead><tr><th>ID</th><th>Severity</th><th>Title</th><th>Applicability</th><th>Location</th></tr></thead><tbody>\n";
    for (const auto& f : all_findings) {
        std::string short_loc = compact_location_label(f);
        html << "<tr><td><b>" << escape_html_str(f.id) << "</b></td><td><span class=\"sev sev-" << escape_html_str(f.severity)
             << "\">" << escape_html_str(f.severity) << "</span></td><td>" << escape_html_str(compact_table_cell(f.title, 105))
             << (f.poc_verified ? " <b>[PoC]</b>" : "") << "</td><td>"
             << escape_html_str(compact_table_cell(f.applicability, 125)) << "</td><td><code>" << escape_html_breakable_code(short_loc) << "</code></td></tr>\n";
    }
    html << "</tbody></table>\n";

    html << "<h2>Confirmed Findings</h2>\n";
    for (const auto& f : all_findings) {
        html << "<div class=\"card\"><h3>" << escape_html_str(f.id) << " <span class=\"sev sev-" << escape_html_str(f.severity)
             << "\">" << escape_html_str(f.severity) << "</span> — " << escape_html_str(f.title) << "</h3>\n";
        html << "<p><b>Location:</b> <code>" << escape_html_breakable_code(f.file) << "#L" << f.start_line << "-L" << f.end_line << "</code><br>"
             << "<b>Applicability:</b> " << escape_html_str(compact_table_cell(f.applicability, 900)) << "<br>"
             << "<b>Caller Trace:</b> " << escape_html_str(f.caller_trace) << "</p>\n";
        html << "<pre><code>" << escape_html_str(f.verbatim_code) << "</code></pre>\n";
        for (const auto& al : f.additional_locations) {
            html << "<p><b>Corroborating Code (<code>" << escape_html_breakable_code(al.file) << "#L" << al.start_line << "-L" << al.end_line << "</code>):</b></p>\n";
            html << "<pre><code>" << escape_html_str(al.verbatim_code) << "</code></pre>\n";
        }
        html << "<p><b>Technical Mechanics:</b><br>" << escape_html_str(f.attack_mechanics) << "</p>\n";
        html << "<p><b>Remediation:</b><br>" << escape_html_str(f.remediation) << "</p></div>\n";
    }
    if (!ruled_out.empty()) {
        html << "<h2>Verified Safe Controls &amp; Ruled-Out Checks</h2><ul>\n";
        for (const auto& r : ruled_out) {
            html << "<li><b>" << escape_html_str(r.area) << "</b> (<code>" << escape_html_str(r.file) << "</code>): "
                 << escape_html_str(r.reason) << "</li>\n";
        }
        html << "</ul>\n";
    }
    html << "</body></html>\n";

    fs::path html_path = fs::absolute(artifacts_dir / "audit_report.html");
    {
        std::string hs = html.str();
        std::ofstream f(html_path, std::ios::binary | std::ios::trunc);
        f.write(hs.data(), (std::streamsize)hs.size());
    }

    // Attempt native zero-dependency PDF generation via installed Chrome/Edge headless if present
    fs::path pdf_path = fs::absolute(artifacts_dir / "audit_report.pdf");
    bool pdf_ready = false;
#if defined(_WIN32) || defined(_WIN64)
    const std::vector<std::string> browsers = {
        "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
        "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
        "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe"
    };
    for (const auto& br : browsers) {
        if (!fs::exists(br, ec)) continue;
        std::string file_uri = "file:///" + html_path.generic_string();
        std::string cmd = "\"" + br + "\" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf=\"" + pdf_path.string() + "\" \"" + file_uri + "\"";
        int brc = -1;
        run_process_capture(cmd, "", 15000, 2048, &brc);
        if (fs::exists(pdf_path, ec) && fs::file_size(pdf_path, ec) > 512) {
            pdf_ready = true;
            break;
        }
    }
#endif

    return {
        {"ok", true},
        {"session_id", sid},
        {"findings_count", all_findings.size()},
        {"ruled_out_count", ruled_out.size()},
        {"markdown", final_md},
        {"pdf_generated", pdf_ready},
        {"exports", {
            {"md", "/api/audit/export/" + sid + "/md"},
            {"sarif", "/api/audit/export/" + sid + "/sarif"},
            {"html", "/api/audit/export/" + sid + "/html"},
            {"pdf", "/api/audit/export/" + sid + "/pdf"}
        }}
    };
}

// ════════════════════════════════════════════════════════════════════════════════
//  HTTP API Endpoints for Audit V2 Engine
// ════════════════════════════════════════════════════════════════════════════════

void register_audit_v2_routes(httplib::Server& svr) {
    svr.Post("/api/audit/pass0", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            std::string sid = body.value("session_id", "audit_v2");
            std::string prompt = body.value("prompt", "");
            // Security (FINDING-002): Never trust client-supplied authorized_paths or workspace_boundary_enforced=false
            std::vector<std::string> auth_paths = moecher::tooling::get_server_authorized_paths();
            if (!moecher::tooling::g_unsafe_no_workspace_boundary) {
                fs::path ws_root = fs::path(moecher::tooling::get_workspace_directory());
                fs::path prompt_ext = extract_explicit_dir_from_prompt(prompt);
                if (!prompt_ext.empty() && !is_dir_within_or_authorized(prompt_ext, ws_root, auth_paths)) {
                    json auth_resp = {
                        {"ok", false},
                        {"authorization_required", {
                            {"tool", "security_audit"},
                            {"path", prompt_ext.generic_string()}
                        }}
                    };
                    res.set_content(auth_resp.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
                    return;
                }
            }
            auto r = run_pass0_recon(sid, prompt, auth_paths);
            if (!r.ok) {
                res.set_content(json{{"ok", false}, {"error", r.error_message}}.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
                return;
            }
            json slices = build_slice_prompts_json(r.session_id, r);
            json resp = {
                {"ok", r.ok},
                {"session_id", r.session_id},
                {"repo_root_abs", r.repo_root_abs},
                {"repo_rel_prefix", r.repo_rel_prefix},
                {"checked_out_ref", r.checked_out_ref},
                {"prod_grep_scope", r.prod_grep_scope},
                {"cpp_native_detected", r.cpp_native_detected},
                {"head_sha", r.head_sha},
                {"git_present", r.git_present},
                {"git_historical_checkout", r.git_historical_checkout},
                {"bff_or_token_service_detected", r.bff_or_token_service_detected},
                {"total_source_files", r.total_source_files},
                {"total_lines_of_code", r.total_lines_of_code},
                {"git_hits_count", r.git_hits.size()},
                {"helm_drift_count", r.helm_config_drift.size()},
                {"recon_markdown", r.recon_markdown},
                {"slices", slices},
                {"verify_poc_default", g_verify_poc}
            };
            res.set_content(resp.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"ok", false}, {"error", e.what()}}.dump(), "application/json");
        }
    });

    svr.Get(R"(/api/audit/ledger/([A-Za-z0-9_-]{1,80}))", [](const httplib::Request& req, httplib::Response& res) {
        std::string sid = req.matches[1].str();
        auto findings = load_findings_ledger(sid);
        auto ruled_out = load_ruled_out_ledger(sid);
        json farr = json::array(), rarr = json::array();
        for (const auto& f : findings) farr.push_back(finding_to_json(f));
        for (const auto& r : ruled_out) {
            rarr.push_back({{"area", r.area}, {"file", r.file}, {"reason", r.reason}, {"source", r.source}});
        }
        res.set_content(json{{"ok", true}, {"findings", farr}, {"ruled_out", rarr}}.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });

    svr.Post("/api/audit/dedup", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            json out = deduplicate_findings_ledger(body.value("session_id", ""));
            res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"ok", false}, {"error", e.what()}}.dump(), "application/json");
        }
    });

    svr.Post("/api/audit/critic-context", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            json out = build_critic_context_for_finding(body.value("session_id", ""), body.value("finding_id", ""));
            res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"ok", false}, {"error", e.what()}}.dump(), "application/json");
        }
    });

    svr.Post("/api/audit/critic-verdict", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            json out = apply_critic_verdict(body.value("session_id", ""), body.value("finding_id", ""), body.value("verdict", json::object()));
            res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"ok", false}, {"error", e.what()}}.dump(), "application/json");
        }
    });

    svr.Post("/api/audit/poc-prepare", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            json out = prepare_poc_sandbox(body.value("session_id", ""), body.value("finding_id", ""));
            res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"ok", false}, {"error", e.what()}}.dump(), "application/json");
        }
    });

    svr.Post("/api/audit/poc-run", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            json out = execute_poc_test_in_sandbox(
                body.value("session_id", ""),
                body.value("finding_id", ""),
                body.value("test_rel_path", ""),
                body.value("test_code", ""),
                body.value("test_selector", ""));
            res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"ok", false}, {"error", e.what()}}.dump(), "application/json");
        }
    });

    svr.Post("/api/audit/poc-cleanup", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            cleanup_poc_sandbox(body.value("session_id", ""));
            res.set_content("{\"ok\":true}", "application/json");
        } catch (...) {
            res.set_content("{\"ok\":false}", "application/json");
        }
    });

    svr.Post("/api/audit/render", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            json out = render_audit_outputs(
                body.value("session_id", ""),
                body.value("executive_summary", ""),
                body.value("remediation_roadmap", ""));
            res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"ok", false}, {"error", e.what()}}.dump(), "application/json");
        }
    });

    svr.Get(R"(/api/audit/export/([A-Za-z0-9_-]{1,80})/(md|sarif|html|pdf))", [](const httplib::Request& req, httplib::Response& res) {
        std::string sid = sanitize_session_id(req.matches[1].str());
        std::string fmt = req.matches[2].str();
        fs::path artifacts_dir = get_audit_session_dir(sid) / "artifacts";
        fs::path target;
        std::string mime = "text/plain; charset=utf-8";
        std::string dl_name = "security_audit_" + sid + "." + fmt;

        if (fmt == "md") { target = artifacts_dir / "audit_report.md"; mime = "text/markdown; charset=utf-8"; }
        else if (fmt == "sarif") { target = artifacts_dir / "audit_report.sarif"; mime = "application/sarif+json; charset=utf-8"; }
        else if (fmt == "html") { target = artifacts_dir / "audit_report.html"; mime = "text/html; charset=utf-8"; }
        else if (fmt == "pdf") { target = artifacts_dir / "audit_report.pdf"; mime = "application/pdf"; }

        std::error_code ec;
        if (!fs::exists(target, ec)) {
            if (fmt == "pdf" && fs::exists(artifacts_dir / "audit_report.html", ec)) {
                // Fallback: open printable HTML with auto-print trigger if headless browser wasn't installed
                std::ifstream hf(artifacts_dir / "audit_report.html", std::ios::binary);
                std::string html((std::istreambuf_iterator<char>(hf)), std::istreambuf_iterator<char>());
                html += "\n<script>window.onload=()=>window.print();</script>";
                res.set_content(html, "text/html; charset=utf-8");
                return;
            }
            res.status = 404;
            res.set_content("{\"ok\":false,\"error\":\"Export artifact not found\"}", "application/json");
            return;
        }
        std::ifstream in(target, std::ios::binary);
        std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        res.set_header("Content-Disposition", "attachment; filename=\"" + dl_name + "\"");
        res.set_content(bytes, mime);
    });

    // Resolve and load a source file referenced in Chat / Agentic / Security Audit reports for the interactive Code Editor
    svr.Post("/api/workspace/open-file", [](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            std::string raw_path = trim_ws(body.value("path", ""));
            std::string session_id = trim_ws(body.value("session_id", ""));
            std::string commit_sha = trim_ws(body.value("commit_sha", ""));
            // Security (FINDING-002): Consult only server-owned authorized paths
            std::vector<std::string> auth_paths = moecher::tooling::get_server_authorized_paths();
            if (raw_path.empty()) {
                res.status = 400;
                res.set_content("{\"ok\":false,\"error\":\"Empty file path\"}", "application/json");
                return;
            }

            // Strip any accidental #L123 or :123 suffix if passed in raw_path
            {
                size_t hash_p = raw_path.find('#');
                if (hash_p != std::string::npos) raw_path = raw_path.substr(0, hash_p);
                // Strip :line (preserving Windows drive letter C:/...)
                size_t col_p = raw_path.find(':', (raw_path.size() >= 2 && std::isalpha((unsigned char)raw_path[0]) && raw_path[1] == ':') ? 2 : 0);
                if (col_p != std::string::npos) raw_path = raw_path.substr(0, col_p);
            }
            for (char& c : raw_path) if (c == '\\') c = '/';
            while (raw_path.rfind("file:///", 0) == 0) {
#if defined(_WIN32) || defined(_WIN64)
                raw_path.erase(0, 8);
#else
                raw_path.erase(0, 7);
#endif
            }
            while (raw_path.rfind("./", 0) == 0) raw_path.erase(0, 2);
            raw_path = trim_ws(raw_path);
            if (raw_path.empty()) {
                res.status = 400;
                res.set_content("{\"ok\":false,\"error\":\"Invalid file path\"}", "application/json");
                return;
            }

            std::error_code ec;
            fs::path ws_root = fs::path(moecher::tooling::get_workspace_directory());
            fs::path audit_root;
            {
                std::lock_guard<std::mutex> lock(g_audit_mutex);
                std::string sid = sanitize_session_id(session_id.empty() ? g_active_audit_session_id : session_id);
                if (!sid.empty()) {
                    fs::path p0 = get_audit_session_dir(sid) / "pass0_recon.json";
                    if (fs::exists(p0, ec)) {
                        std::ifstream p0_in(p0, std::ios::binary);
                        try {
                            json pj = json::parse(p0_in);
                            std::string r = pj.value("repo_root_abs", "");
                            if (!r.empty() && fs::exists(r, ec) && fs::is_directory(r, ec)) {
                                audit_root = fs::canonical(r, ec);
                            }
                        } catch (...) {}
                    }
                }
                if (audit_root.empty() && !g_active_audit_repo_abs.empty() &&
                    fs::exists(g_active_audit_repo_abs, ec) && fs::is_directory(g_active_audit_repo_abs, ec)) {
                    audit_root = fs::canonical(g_active_audit_repo_abs, ec);
                }
            }
            if (!audit_root.empty()) {
                auth_paths.push_back(audit_root.generic_string());
            }

            auto is_allowed_file = [&](const fs::path& cand_file) -> bool {
                std::error_code aec;
                if (!fs::exists(cand_file, aec) || !fs::is_regular_file(cand_file, aec)) return false;
                fs::path canon = fs::canonical(cand_file, aec);
                if (aec) return false;
                for (const auto& comp : canon) {
                    std::string part = to_lower_ascii(comp.string());
                    if (part == ".env" || part.rfind(".env.", 0) == 0 || part == ".git" || part == ".ssh" ||
                        part == ".aws" || part == ".moecher_config.json" || part == ".moecher_cookies.json" ||
                        part == "cookie_jar.json" || part == "mcp_servers.json" || part == "server_config.json" ||
                        part == "oauth_creds.json") {
                        return false;
                    }
                }
                if (moecher::tooling::g_unsafe_no_workspace_boundary) return true;
                return is_dir_within_or_authorized(canon.parent_path(), ws_root, auth_paths);
            };

            // Build ordered search roots: [audit_root, ws_root, immediate subdirs of ws_root]
            std::vector<fs::path> search_roots;
            auto push_unique_root = [&](const fs::path& r) {
                std::error_code rec;
                if (r.empty() || !fs::exists(r, rec) || !fs::is_directory(r, rec)) return;
                fs::path cr = fs::canonical(r, rec);
                if (rec) return;
                for (const auto& ex : search_roots) {
                    if (to_lower_ascii(ex.generic_string()) == to_lower_ascii(cr.generic_string())) return;
                }
                search_roots.push_back(cr);
            };
            push_unique_root(audit_root);
            push_unique_root(ws_root);
            if (!ws_root.empty() && fs::exists(ws_root, ec) && fs::is_directory(ws_root, ec)) {
                for (const auto& entry : fs::directory_iterator(ws_root, ec)) {
                    if (!entry.is_directory(ec)) continue;
                    std::string dn = entry.path().filename().string();
                    if (dn.empty() || dn[0] == '.' || dn == "build" || dn == "node_modules" || dn == "target") continue;
                    push_unique_root(entry.path());
                }
            }

            fs::path matched_abs;
            fs::path matched_root;

            // Pass 1: Direct absolute or root-relative match
            fs::path raw_fs(raw_path);
            if (raw_fs.is_absolute() && is_allowed_file(raw_fs)) {
                matched_abs = fs::canonical(raw_fs, ec);
                matched_root = !audit_root.empty() && is_dir_within_or_authorized(matched_abs.parent_path(), audit_root, {}) ? audit_root : ws_root;
            } else {
                for (const auto& root : search_roots) {
                    std::string sub = raw_path;
                    std::string r_folder = root.filename().string();
                    if (!r_folder.empty() && to_lower_ascii(sub).rfind(to_lower_ascii(r_folder) + "/", 0) == 0) {
                        sub.erase(0, r_folder.size() + 1);
                    }
                    fs::path cand = root / sub;
                    if (is_allowed_file(cand)) {
                        matched_abs = fs::canonical(cand, ec);
                        matched_root = root;
                        break;
                    }
                }
            }

            // Pass 2: Suffix match (e.g. Summary Matrix "service/PolicyService.java") or unique filename match
            if (matched_abs.empty()) {
                std::string low_query = to_lower_ascii(raw_path);
                std::string target_fname_low = to_lower_ascii(fs::path(raw_path).filename().string());
                bool has_slash = (raw_path.find('/') != std::string::npos);

                std::vector<std::pair<fs::path, fs::path>> main_matches, secondary_matches;
                std::vector<fs::path> primary_roots;
                if (!audit_root.empty()) primary_roots.push_back(audit_root);
                if (!ws_root.empty()) {
                    std::error_code wec;
                    fs::path cws = fs::canonical(ws_root, wec);
                    if (!wec && (audit_root.empty() || to_lower_ascii(cws.generic_string()) != to_lower_ascii(audit_root.generic_string()))) {
                        primary_roots.push_back(cws);
                    }
                }

                for (const auto& root : primary_roots) {
                    fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec), end_it;
                    for (; it != end_it; it.increment(ec)) {
                        if (ec) { ec.clear(); continue; }
                        if (it.depth() > 12) { it.disable_recursion_pending(); continue; }
                        std::string dn = it->path().filename().string();
                        if (it->is_directory(ec)) {
                            if (dn == ".git" || dn == "node_modules" || dn == "target" || dn == "build" || dn == "__pycache__" || dn == ".moecher_runtime") {
                                it.disable_recursion_pending();
                            }
                            continue;
                        }
                        if (!it->is_regular_file(ec)) continue;
                        if (to_lower_ascii(dn) != target_fname_low) continue;
                        std::string rel_g = fs::relative(it->path(), root, ec).generic_string();
                        std::string rel_low = to_lower_ascii(rel_g);
                        bool ok_match = has_slash
                            ? (rel_low == low_query || (rel_low.size() > low_query.size() && rel_low.compare(rel_low.size() - low_query.size() - 1, low_query.size() + 1, "/" + low_query) == 0))
                            : true;
                        if (!ok_match) continue;
                        if (!is_allowed_file(it->path())) continue;
                        if (rel_low.find("/test/") == std::string::npos && rel_low.rfind("test/", 0) != 0 && rel_low.find("demo") == std::string::npos) {
                            main_matches.push_back({it->path(), root});
                        } else {
                            secondary_matches.push_back({it->path(), root});
                        }
                    }
                    if (!main_matches.empty() || !secondary_matches.empty()) break;
                }
                const auto& chosen = !main_matches.empty() ? main_matches : secondary_matches;
                if (!chosen.empty()) {
                    matched_abs = fs::canonical(chosen[0].first, ec);
                    matched_root = chosen[0].second;
                }
            }

            // Pass 3: Historical Git commit fallback if file was scrubbed from HEAD
            if (matched_abs.empty() && commit_sha.size() >= 4 && commit_sha.size() <= 40) {
                bool valid_hex = true;
                for (char c : commit_sha) if (!std::isxdigit((unsigned char)c)) { valid_hex = false; break; }
                if (valid_hex) {
                    fs::path git_root = !audit_root.empty() ? audit_root : ws_root;
                    if (!git_root.empty() && fs::exists(git_root / ".git", ec)) {
                        int gec = -1;
                        std::string blob_out = run_process_capture(
                            "git show " + commit_sha + ":\"" + raw_path + "\"",
                            git_root.string(), 8000, 512 * 1024, &gec);
                        std::string lang = infer_code_fence_lang(raw_path);
                        if (gec != 0 || blob_out.empty()) {
                            blob_out = run_process_capture(
                                "git show --no-color -U8 " + commit_sha + " -- \"" + raw_path + "\"",
                                git_root.string(), 8000, 512 * 1024, &gec);
                            if (gec != 0 || blob_out.find("@@") == std::string::npos) {
                                blob_out = run_process_capture(
                                    "git show --no-color -U8 " + commit_sha,
                                    git_root.string(), 8000, 512 * 1024, &gec);
                            }
                            lang = "diff";
                        }
                        if (gec == 0 && !trim_ws(blob_out).empty()) {
                            // Normalize CRLF -> LF
                            std::string clean_txt;
                            clean_txt.reserve(blob_out.size());
                            int line_cnt = 1;
                            for (char ch : blob_out) {
                                if (ch == '\r') continue;
                                if (ch == '\n') line_cnt++;
                                clean_txt.push_back(ch);
                            }
                            json out = {
                                {"ok", true},
                                {"display_path", raw_path + " @ " + commit_sha.substr(0, 8)},
                                {"abs_path", (git_root / raw_path).generic_string()},
                                {"language", lang},
                                {"total_lines", line_cnt},
                                {"content", clean_txt}
                            };
                            res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
                            return;
                        }
                    }
                }
            }

            if (matched_abs.empty()) {
                res.status = 404;
                res.set_content(json{{"ok", false}, {"error", "File not found in workspace: " + raw_path}}.dump(), "application/json");
                return;
            }

            auto fsize = fs::file_size(matched_abs, ec);
            if (!ec && fsize > 2 * 1024 * 1024) {
                res.status = 413;
                res.set_content("{\"ok\":false,\"error\":\"File exceeds 2 MB editor preview limit\"}", "application/json");
                return;
            }

            std::ifstream in(matched_abs, std::ios::binary);
            if (!in.is_open()) {
                res.status = 500;
                res.set_content("{\"ok\":false,\"error\":\"Unable to open file\"}", "application/json");
                return;
            }
            std::string raw_bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            size_t probe_len = std::min<size_t>(raw_bytes.size(), 4096);
            for (size_t i = 0; i < probe_len; ++i) {
                if (raw_bytes[i] == '\0') {
                    res.status = 415;
                    res.set_content("{\"ok\":false,\"error\":\"Binary file cannot be opened in text editor\"}", "application/json");
                    return;
                }
            }

            std::string clean_content;
            clean_content.reserve(raw_bytes.size());
            int total_lines = 1;
            for (char ch : raw_bytes) {
                if (ch == '\r') continue;
                if (ch == '\n') total_lines++;
                clean_content.push_back(ch);
            }

            std::string disp_rel = matched_abs.filename().string();
            if (!matched_root.empty()) {
                std::string r = fs::relative(matched_abs, matched_root, ec).generic_string();
                if (!ec && !r.empty() && r.rfind("..", 0) != 0) disp_rel = r;
            }

            json out = {
                {"ok", true},
                {"display_path", disp_rel},
                {"abs_path", matched_abs.generic_string()},
                {"language", infer_code_fence_lang(matched_abs.generic_string())},
                {"total_lines", total_lines},
                {"content", clean_content}
            };
            res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"ok", false}, {"error", e.what()}}.dump(), "application/json");
        }
    });
}

} // namespace moecher::audit
