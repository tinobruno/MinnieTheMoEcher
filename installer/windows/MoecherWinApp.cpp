// ==============================================================================
//  Minnie — Native Windows Desktop UI, System Tray & Workbench (Minnie.exe)
// ==============================================================================
//  Part of the MinnieTheMoEcher project:
//    - Minnie  (Minnie.exe / Minnie.app / Web UI) : User Interface & Workbench
//    - Moecher (moecher.exe / moecher)            : Server, Inference & Agentic Runtime
// ==============================================================================

#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <windowsx.h>
#include <shellapi.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <dwmapi.h>
#include <dxgi.h>
#include <winhttp.h>
#include <objbase.h>
#include <objidl.h>

#include <algorithm>
using std::min;
using std::max;
#include <gdiplus.h>

#include <WebView2.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "../shared/launcher_hub.hpp"

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {

// Custom window messages & command IDs
constexpr UINT WM_APP_TRAYICON       = WM_APP + 10;
constexpr UINT WM_APP_CONSOLE_LOG    = WM_APP + 11;
constexpr UINT WM_APP_ENGINE_READY   = WM_APP + 12;
constexpr UINT WM_APP_ENGINE_EXITED  = WM_APP + 13;
constexpr UINT WM_APP_DOWNLOAD_DONE  = WM_APP + 14;
constexpr UINT WM_APP_ACTIVATE       = WM_APP + 15;

constexpr UINT IDM_SHOW_HUB          = 1001;
constexpr UINT IDM_SHOW_WORKBENCH    = 1002;
constexpr UINT IDM_ADD_MODEL_FOLDER  = 1003;
constexpr UINT IDM_CHOOSE_WORKSPACE  = 1004;
constexpr UINT IDM_OPEN_IN_BROWSER   = 1005;
constexpr UINT IDM_RELOAD_VIEW       = 1006;
constexpr UINT IDM_OPEN_WORKSPACE    = 1007;
constexpr UINT IDM_OPEN_MODELS       = 1008;
constexpr UINT IDM_VIEW_LOG          = 1009;
constexpr UINT IDM_STOP_SERVER       = 1010;
constexpr UINT IDM_HIDE_TO_TRAY      = 1011;
constexpr UINT IDM_SHOW_WINDOW       = 1012;
constexpr UINT IDM_ABOUT             = 1013;
constexpr UINT IDM_QUIT_APP          = 1014;
constexpr UINT IDM_WIN_MINIMIZE      = 1015;
constexpr UINT IDM_WIN_MAX_RESTORE   = 1016;
constexpr UINT IDM_QUICK_SWITCH_BASE = 2000;
constexpr UINT IDM_QUICK_SWITCH_MAX  = 2199;

constexpr wchar_t kWndClassName[]    = L"MinnieDesktopWorkbenchWnd";
constexpr wchar_t kPopupClassName[]  = L"MinnieModernPopupMenuWnd";
constexpr wchar_t kMutexName[]       = L"Local\\MinnieDesktopWorkbenchSingleton";

void add_rounded_rect(Gdiplus::GraphicsPath& path, const Gdiplus::RectF& r, float rad) {
    path.Reset();
    if (rad <= 0.5f || r.Width <= 1.0f || r.Height <= 1.0f) {
        path.AddRectangle(r);
        return;
    }
    float d = std::min({rad * 2.0f, r.Width, r.Height});
    path.AddArc(r.X, r.Y, d, d, 180.0f, 90.0f);
    path.AddArc(r.X + r.Width - d, r.Y, d, d, 270.0f, 90.0f);
    path.AddArc(r.X + r.Width - d, r.Y + r.Height - d, d, d, 0.0f, 90.0f);
    path.AddArc(r.X, r.Y + r.Height - d, d, d, 90.0f, 90.0f);
    path.CloseFigure();
}

void enable_win32_dark_menus() {
    HMODULE ux = LoadLibraryExW(L"uxtheme.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!ux) return;
    using SetPreferredAppModeFn = int(WINAPI*)(int);
    using FlushMenuThemesFn     = void(WINAPI*)();
    auto set_mode = reinterpret_cast<SetPreferredAppModeFn>(GetProcAddress(ux, MAKEINTRESOURCEA(135)));
    auto flush_th = reinterpret_cast<FlushMenuThemesFn>(GetProcAddress(ux, MAKEINTRESOURCEA(136)));
    if (set_mode) set_mode(2 /*ForceDark*/);
    if (flush_th) flush_th();
}

struct ModernMenuItem {
    UINT cmd_id = 0;
    std::wstring label;
    std::wstring right_text;
    bool separator = false;
    bool header = false;
    bool enabled = true;
    bool checked = false;
    bool danger = false;
};

// Minimal zero-WRL COM base helper for WebView2 callback interfaces
template <typename Interface>
class ComHandlerBase : public Interface {
    std::atomic<ULONG> ref_{1};
public:
    virtual ~ComHandlerBase() = default;
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        if (riid == IID_IUnknown || riid == __uuidof(Interface)) {
            *ppv = static_cast<Interface*>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++ref_; }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r = --ref_;
        if (r == 0) delete this;
        return r;
    }
};

class EnvCompletedHandler final : public ComHandlerBase<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler> {
    std::function<HRESULT(HRESULT, ICoreWebView2Environment*)> fn_;
public:
    explicit EnvCompletedHandler(std::function<HRESULT(HRESULT, ICoreWebView2Environment*)> fn) : fn_(std::move(fn)) {}
    HRESULT STDMETHODCALLTYPE Invoke(HRESULT res, ICoreWebView2Environment* env) override { return fn_(res, env); }
};

class ControllerCompletedHandler final : public ComHandlerBase<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler> {
    std::function<HRESULT(HRESULT, ICoreWebView2Controller*)> fn_;
public:
    explicit ControllerCompletedHandler(std::function<HRESULT(HRESULT, ICoreWebView2Controller*)> fn) : fn_(std::move(fn)) {}
    HRESULT STDMETHODCALLTYPE Invoke(HRESULT res, ICoreWebView2Controller* ctrl) override { return fn_(res, ctrl); }
};

class WebMessageHandler final : public ComHandlerBase<ICoreWebView2WebMessageReceivedEventHandler> {
    std::function<HRESULT(ICoreWebView2*, ICoreWebView2WebMessageReceivedEventArgs*)> fn_;
public:
    explicit WebMessageHandler(std::function<HRESULT(ICoreWebView2*, ICoreWebView2WebMessageReceivedEventArgs*)> fn) : fn_(std::move(fn)) {}
    HRESULT STDMETHODCALLTYPE Invoke(ICoreWebView2* s, ICoreWebView2WebMessageReceivedEventArgs* a) override { return fn_(s, a); }
};

class NewWindowHandler final : public ComHandlerBase<ICoreWebView2NewWindowRequestedEventHandler> {
    std::function<HRESULT(ICoreWebView2*, ICoreWebView2NewWindowRequestedEventArgs*)> fn_;
public:
    explicit NewWindowHandler(std::function<HRESULT(ICoreWebView2*, ICoreWebView2NewWindowRequestedEventArgs*)> fn) : fn_(std::move(fn)) {}
    HRESULT STDMETHODCALLTYPE Invoke(ICoreWebView2* s, ICoreWebView2NewWindowRequestedEventArgs* a) override { return fn_(s, a); }
};

class AccelKeyHandler final : public ComHandlerBase<ICoreWebView2AcceleratorKeyPressedEventHandler> {
    std::function<HRESULT(ICoreWebView2Controller*, ICoreWebView2AcceleratorKeyPressedEventArgs*)> fn_;
public:
    explicit AccelKeyHandler(std::function<HRESULT(ICoreWebView2Controller*, ICoreWebView2AcceleratorKeyPressedEventArgs*)> fn) : fn_(std::move(fn)) {}
    HRESULT STDMETHODCALLTYPE Invoke(ICoreWebView2Controller* s, ICoreWebView2AcceleratorKeyPressedEventArgs* a) override { return fn_(s, a); }
};

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return L"";
    int len = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    if (len <= 0) return L"";
    std::wstring out(len, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), out.data(), len);
    return out;
}

std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return "";
    int len = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    if (len <= 0) return "";
    std::string out(len, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), out.data(), len, nullptr, nullptr);
    return out;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    }
    return s;
}

std::wstring quote_cmd_arg(const std::wstring& arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        return arg;
    }
    std::wstring q = L"\"";
    for (auto it = arg.begin();; ++it) {
        size_t backslashes = 0;
        while (it != arg.end() && *it == L'\\') {
            ++it;
            ++backslashes;
        }
        if (it == arg.end()) {
            q.append(backslashes * 2, L'\\');
            break;
        } else if (*it == L'"') {
            q.append(backslashes * 2 + 1, L'\\');
            q.push_back(L'"');
        } else {
            q.append(backslashes, L'\\');
            q.push_back(*it);
        }
    }
    q.push_back(L'"');
    return q;
}

bool is_local_port_free(int port) {
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return false;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int rc = bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    closesocket(s);
    return (rc == 0);
}

int pick_available_port(int preferred) {
    if (is_local_port_free(preferred)) return preferred;
    for (int p = preferred + 2; p < preferred + 40; p += 2) {
        if (is_local_port_free(p)) return p;
    }
    return preferred;
}

struct HardwareInfo {
    std::string gpu_name = "Local x64 GPU";
    int vram_gb = 16;
    int ram_gb = 16;
    bool is_amd = false;
    bool is_nvidia = false;
};

HardwareInfo detect_windows_hardware() {
    HardwareInfo hw;
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms) && ms.ullTotalPhys > 0) {
        hw.ram_gb = std::max(4, (int)((ms.ullTotalPhys + (512ULL * 1024 * 1024)) / (1024ULL * 1024 * 1024)));
    }

    IDXGIFactory1* factory = nullptr;
    if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) && factory) {
        uint64_t best_score = 0;
        IDXGIAdapter1* adapter = nullptr;
        for (UINT idx = 0; factory->EnumAdapters1(idx, &adapter) != DXGI_ERROR_NOT_FOUND; ++idx) {
            DXGI_ADAPTER_DESC1 desc{};
            if (SUCCEEDED(adapter->GetDesc1(&desc))) {
                if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
                    uint64_t ded = (uint64_t)desc.DedicatedVideoMemory;
                    uint64_t shr = (uint64_t)desc.SharedSystemMemory;
                    uint64_t score = ded * 4 + shr;
                    if (score > best_score) {
                        best_score = score;
                        hw.gpu_name = wide_to_utf8(desc.Description);
                        hw.is_amd = (desc.VendorId == 0x1002);
                        hw.is_nvidia = (desc.VendorId == 0x10DE);
                        if (ded >= (2ULL * 1024 * 1024 * 1024)) {
                            hw.vram_gb = (int)((ded + (512ULL * 1024 * 1024)) / (1024ULL * 1024 * 1024));
                        } else {
                            // Unified / APU memory (e.g. Ryzen AI Max / Strix Halo)
                            uint64_t pool = ded + shr;
                            hw.vram_gb = std::max(4, (int)((pool + (512ULL * 1024 * 1024)) / (1024ULL * 1024 * 1024)));
                        }
                    }
                }
            }
            adapter->Release();
        }
        factory->Release();
    }
    return hw;
}

bool is_directory_writable(const fs::path& dir) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) return false;
    fs::path probe = dir / ".moecher_write_probe.tmp";
    std::ofstream f(probe, std::ios::binary);
    if (!f.is_open()) return false;
    f.close();
    fs::remove(probe, ec);
    return true;
}

struct DiscoveredModelInfo {
    std::string manifest;
    std::string name;
    std::string architecture;
    std::string dtype;
    double size_gb = 0.0;
    bool vision = false;
};

} // namespace

class MoecherWinLauncher {
public:
    HINSTANCE hinst_ = nullptr;
    HWND hwnd_ = nullptr;
    HWND popup_hwnd_ = nullptr;
    HICON app_icon_ = nullptr;
    NOTIFYICONDATAW nid_{};
    bool tray_added_ = false;
    bool shown_tray_balloon_ = false;

    // Modern dark top-bar & rounded popup dropdown state
    struct TopBarPill {
        int id = -1; // 0..3 = menu dropdowns, 10 = security pill, 11 = status pill, 12 = hub/chat toggle
        RECT rc{};
    };
    std::vector<TopBarPill> topbar_pills_;
    int hovered_pill_id_ = -1;
    int open_menu_id_ = -1;
    ULONGLONG last_popup_close_tick_ = 0;
    int closed_menu_id_ = -1;
    bool tracking_mouse_ = false;
    std::vector<ModernMenuItem> popup_items_;
    std::vector<RECT> popup_item_rects_;
    int popup_hover_idx_ = -1;
    bool popup_tracking_mouse_ = false;

    ICoreWebView2Environment* webview_env_ = nullptr;
    ICoreWebView2Controller* webview_ctrl_ = nullptr;
    ICoreWebView2* webview_ = nullptr;
    bool webview_ready_ = false;

    HANDLE job_handle_ = nullptr;
    HANDLE engine_proc_ = nullptr;
    std::atomic<uint64_t> engine_gen_{0};
    HANDLE download_proc_ = nullptr;
    std::atomic<uint64_t> download_gen_{0};

    HardwareInfo hw_;
    fs::path exe_dir_;
    fs::path runtime_cwd_dir_;
    fs::path app_support_dir_;
    fs::path models_dir_;
    fs::path default_workspace_dir_;
    fs::path workspace_dir_;
    fs::path logs_dir_;
    fs::path log_file_path_;
    fs::path state_file_path_;
    fs::path webview_data_dir_;

    std::string active_manifest_path_;
    std::string active_model_name_;
    int active_port_ = 8001;
    bool engine_ready_ = false;
    bool showing_hub_ = true;
    bool auto_launch_last_ = false;
    bool is_quitting_ = false;

    // Opt-in runtime security flags (matching MoecherMacApp.mm)
    bool agentic_mode_ = false;
    bool enable_tools_ = false;
    bool allow_file_write_ = false;
    bool allow_host_exec_ = false;     // ALWAYS starts OFF on cold launch
    bool headless_browsing_ = false;   // ALWAYS starts OFF on cold launch
    std::string launched_config_sig_;

    std::vector<std::string> extra_model_dirs_;
    std::vector<DiscoveredModelInfo> discovered_models_;

    explicit MoecherWinLauncher(HINSTANCE hinst) : hinst_(hinst) {}

    ~MoecherWinLauncher() {
        close_popup_menu();
        stop_download_task();
        stop_engine_task();
        remove_tray_icon();
        if (webview_ctrl_) { webview_ctrl_->Close(); webview_ctrl_->Release(); webview_ctrl_ = nullptr; }
        if (webview_) { webview_->Release(); webview_ = nullptr; }
        if (webview_env_) { webview_env_->Release(); webview_env_ = nullptr; }
        if (job_handle_) { CloseHandle(job_handle_); job_handle_ = nullptr; }
    }

    bool init() {
        hw_ = detect_windows_hardware();
        init_job_object();
        init_directories_and_state();
        if (!create_main_window()) return false;
        setup_tray_icon();
        rescan_models();
        init_webview2();
        return true;
    }

    void init_job_object() {
        job_handle_ = CreateJobObjectW(nullptr, nullptr);
        if (job_handle_) {
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
            info.BasicLimitInformation.LimitFlags =
                JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK;
            SetInformationJobObject(job_handle_, JobObjectExtendedLimitInformation, &info, sizeof(info));
        }
    }

    void init_directories_and_state() {
        wchar_t exe_buf[MAX_PATH * 4] = {};
        GetModuleFileNameW(nullptr, exe_buf, (DWORD)(sizeof(exe_buf) / sizeof(wchar_t)));
        exe_dir_ = fs::path(exe_buf).parent_path();

        fs::path local_app;
        wchar_t* appdata_ptr = nullptr;
        if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_LocalAppData, 0, nullptr, &appdata_ptr)) && appdata_ptr) {
            local_app = fs::path(appdata_ptr);
            CoTaskMemFree(appdata_ptr);
        } else {
            local_app = exe_dir_;
        }

        app_support_dir_       = local_app / "MinnieTheMoEcher";
        webview_data_dir_      = app_support_dir_ / "WebView2Data";
        logs_dir_              = app_support_dir_ / "logs";
        log_file_path_         = logs_dir_ / "moecher.log";
        state_file_path_       = app_support_dir_ / "launcher_state.json";

        // Use the install/portable/project directory as moecher.exe's working directory whenever writable
        // (and not inside Program Files) so existing sessions/, workspace/, mcp_servers.json, and configs
        // are 100% shared between MinnieTheMoEcher.exe and CLI moecher.exe!
        std::error_code ec;
        const bool in_prog_files = to_lower_ascii(exe_dir_.string()).find("program files") != std::string::npos;
        const bool from_build_subdir = fs::exists(exe_dir_.parent_path() / "CMakeLists.txt", ec) &&
                                       fs::is_directory(exe_dir_.parent_path() / "sessions", ec);
        if (from_build_subdir && is_directory_writable(exe_dir_.parent_path())) {
            runtime_cwd_dir_ = exe_dir_.parent_path();
        } else if (!in_prog_files && is_directory_writable(exe_dir_)) {
            runtime_cwd_dir_ = exe_dir_;
        } else {
            runtime_cwd_dir_ = app_support_dir_;
        }

        default_workspace_dir_ = runtime_cwd_dir_ / "workspace";
        workspace_dir_         = default_workspace_dir_;

        // Prefer <runtime_cwd_dir>/models or <exe_dir>/models when writable
        fs::path local_models = runtime_cwd_dir_ / "models";
        if (fs::is_directory(local_models, ec) && is_directory_writable(local_models)) {
            models_dir_ = local_models;
        } else if (runtime_cwd_dir_ != app_support_dir_) {
            models_dir_ = local_models;
        } else {
            models_dir_ = app_support_dir_ / "models";
        }

        fs::create_directories(app_support_dir_, ec);
        fs::create_directories(models_dir_, ec);
        fs::create_directories(default_workspace_dir_, ec);
        fs::create_directories(logs_dir_, ec);

        // Migrate any sessions created in %LOCALAPPDATA%\MinnieTheMoEcher\sessions back into runtime_cwd_dir_\sessions
        if (runtime_cwd_dir_ != app_support_dir_ && fs::is_directory(app_support_dir_ / "sessions", ec)) {
            fs::create_directories(runtime_cwd_dir_ / "sessions", ec);
            for (const auto& entry : fs::directory_iterator(app_support_dir_ / "sessions", ec)) {
                if (entry.is_regular_file(ec) && entry.path().extension() == ".json") {
                    fs::path dst = runtime_cwd_dir_ / "sessions" / entry.path().filename();
                    if (!fs::exists(dst, ec)) {
                        fs::copy_file(entry.path(), dst, fs::copy_options::skip_existing, ec);
                    }
                }
            }
        }

        // Security invariant: host OS execution ALWAYS resets OFF on cold launch
        allow_host_exec_ = false;
        headless_browsing_ = false;

        if (fs::exists(state_file_path_, ec)) {
            try {
                std::ifstream in(state_file_path_);
                json st = json::parse(in, nullptr, false);
                if (st.is_object()) {
                    active_manifest_path_ = st.value("lastManifest", "");
                    auto_launch_last_     = st.value("autoLaunch", false);
                    int p                 = st.value("port", 8001);
                    if (p >= 1024 && p < 65535) active_port_ = p;
                    std::string ws        = st.value("workspaceDir", "");
                    fs::path legacy_ws    = app_support_dir_ / "workspace";
                    if (!ws.empty() && fs::is_directory(fs::u8path(ws), ec)) {
                        fs::path wsp = fs::u8path(ws);
                        if (runtime_cwd_dir_ != app_support_dir_ &&
                            to_lower_ascii(wsp.lexically_normal().u8string()) == to_lower_ascii(legacy_ws.lexically_normal().u8string())) {
                            workspace_dir_ = default_workspace_dir_;
                        } else {
                            workspace_dir_ = wsp;
                        }
                    }
                    agentic_mode_         = st.value("agenticMode", false);
                    enable_tools_         = st.value("enableTools", false);
                    allow_file_write_     = st.value("allowFileWrite", false);
                    if (agentic_mode_ || allow_file_write_) enable_tools_ = true;
                    if (st.contains("extraModelDirs") && st["extraModelDirs"].is_array()) {
                        for (const auto& item : st["extraModelDirs"]) {
                            if (item.is_string() && !item.get<std::string>().empty()) {
                                extra_model_dirs_.push_back(item.get<std::string>());
                            }
                        }
                    }
                }
            } catch (...) {}
        }
    }

    void save_state() {
        try {
            json st = {
                {"lastManifest", active_manifest_path_},
                {"autoLaunch", auto_launch_last_},
                {"port", active_port_},
                {"workspaceDir", workspace_dir_.u8string()},
                {"agenticMode", agentic_mode_},
                {"enableTools", enable_tools_},
                {"allowFileWrite", allow_file_write_},
                {"extraModelDirs", extra_model_dirs_}
            };
            std::ofstream out(state_file_path_, std::ios::binary | std::ios::trunc);
            out << st.dump(2);
        } catch (...) {}
    }

    std::string current_config_signature() const {
        return std::to_string((int)agentic_mode_) + "|" +
               std::to_string((int)enable_tools_) + "|" +
               std::to_string((int)allow_file_write_) + "|" +
               std::to_string((int)allow_host_exec_) + "|" +
               std::to_string((int)headless_browsing_) + "|" +
               workspace_dir_.u8string();
    }

    std::string security_summary_label() const {
        if (allow_host_exec_ || headless_browsing_) {
            return "\xE2\x9A\xA0\xEF\xB8\x8F UNSAFE HOST EXEC ENABLED (Shell / Local MCP)";
        }
        if (allow_file_write_) {
            return std::string("\xF0\x9F\x94\xA7 ") + (agentic_mode_ ? "Agentic" : "Tools") + " + Workspace File Write";
        }
        if (enable_tools_ || agentic_mode_) {
            return std::string("\xF0\x9F\x94\x8D ") + (agentic_mode_ ? "Agentic" : "Chat + Tools") + " (Read-Only Workspace & Web Tools)";
        }
        return "\xF0\x9F\x9B\xA1\xEF\xB8\x8F Safe Mode (Pure Chat \xE2\x80\x94 Tools & Host Exec Disabled)";
    }

    fs::path resolve_bin_path(const std::string& rel_or_abs, const fs::path& base_dir) const {
        if (rel_or_abs.empty()) return {};
        std::error_code ec;
        fs::path p = fs::u8path(rel_or_abs);
        if (p.is_absolute() && fs::is_regular_file(p, ec)) return p;
        fs::path full = base_dir / p;
        if (fs::is_regular_file(full, ec)) return full;
        fs::path up2 = (base_dir / ".." / ".." / p).lexically_normal();
        if (fs::is_regular_file(up2, ec)) return up2;
        return {};
    }

    bool inspect_manifest(const fs::path& manifest_path, DiscoveredModelInfo& out) const {
        std::string fname = manifest_path.filename().u8string();
        if (fname.rfind("moecher_manifest", 0) != 0 || manifest_path.extension() != ".json") return false;
        std::ifstream f(manifest_path);
        if (!f.is_open()) return false;
        json j = json::parse(f, nullptr, false);
        if (!j.is_object() || !j.contains("model_config") || !j["model_config"].is_object()) return false;
        const auto& mc = j["model_config"];
        fs::path base_dir = manifest_path.parent_path();
        std::error_code ec;

        uint64_t total_bytes = 0;
        fs::path dense = resolve_bin_path(j.value("dense_bin", ""), base_dir);
        if (!dense.empty()) {
            total_bytes += fs::file_size(dense, ec);
        } else if (j.contains("gguf_shard1") && j["gguf_shard1"].is_string()) {
            fs::path s1 = resolve_bin_path(j["gguf_shard1"].get<std::string>(), base_dir);
            if (s1.empty()) return false;
            total_bytes += fs::file_size(s1, ec);
            if (j.contains("gguf_shard2") && j["gguf_shard2"].is_string()) {
                fs::path s2 = resolve_bin_path(j["gguf_shard2"].get<std::string>(), base_dir);
                if (!s2.empty()) total_bytes += fs::file_size(s2, ec);
            }
        } else {
            return false;
        }

        int n_routed = mc.value("n_routed_experts", 0);
        std::string edtype = mc.value("expert_dtype", "");
        if (n_routed > 0 && edtype != "mixed_nvfp4_iq2") {
            std::string exp_bin = j.value("expert_bin", "");
            if (!exp_bin.empty()) {
                fs::path exp_res = resolve_bin_path(exp_bin, base_dir);
                if (exp_res.empty()) return false;
                total_bytes += fs::file_size(exp_res, ec);
            }
        }
        for (const char* opt_k : {"ple_bin", "vision_bin", "mmproj_gguf"}) {
            if (j.contains(opt_k) && j[opt_k].is_string()) {
                fs::path op = resolve_bin_path(j[opt_k].get<std::string>(), base_dir);
                if (!op.empty()) total_bytes += fs::file_size(op, ec);
            }
        }

        std::string name = mc.value("model_name", "");
        if (name.empty()) name = mc.value("model_id", "");
        if (name.empty()) name = base_dir.filename().u8string();

        std::string stem = manifest_path.stem().u8string();
        if (stem.rfind("moecher_manifest_", 0) == 0 && stem.size() > 17) {
            std::string variant = stem.substr(17);
            if (name.find(variant) == std::string::npos) {
                name += " [" + variant + "]";
            }
        }

        fs::path canon = fs::weakly_canonical(manifest_path, ec);
        out.manifest     = (ec ? manifest_path.lexically_normal() : canon).u8string();
        out.name         = name;
        out.architecture = mc.value("architecture", "moe");
        out.dtype        = !edtype.empty() ? edtype : (n_routed > 0 ? "iq2" : "dense");
        out.size_gb      = std::round(((double)total_bytes / (1024.0 * 1024.0 * 1024.0)) * 10.0) / 10.0;
        out.vision       = mc.value("has_vision", false) || j.contains("visual_config") || j.contains("vision_bin") || j.contains("mmproj_gguf");
        return true;
    }

    void rescan_models() {
        std::vector<fs::path> roots;
        std::error_code ec;
        auto push_root = [&](const fs::path& p) {
            if (!p.empty() && fs::is_directory(p, ec)) roots.push_back(p);
        };

        push_root(models_dir_);
        push_root(exe_dir_ / "models");
        push_root(exe_dir_.parent_path() / "models");
        push_root(app_support_dir_ / "models");
        if (const wchar_t* up = _wgetenv(L"USERPROFILE")) {
            if (up[0]) push_root(fs::path(up) / "Moecher" / "models");
        }
        for (const char* drv : {"C:", "D:", "E:", "F:", "G:"}) {
            std::string root_slash = std::string(drv) + "\\";
            if (GetDriveTypeA(root_slash.c_str()) == DRIVE_FIXED) {
                push_root(fs::path(std::string(drv) + "/Moecher/models"));
                push_root(fs::path(std::string(drv) + "/models"));
            }
        }
        for (const auto& extra : extra_model_dirs_) {
            push_root(fs::u8path(extra));
        }

        std::set<std::string> seen;
        std::vector<DiscoveredModelInfo> found;

        auto try_mf = [&](const fs::path& p) {
            std::error_code cec;
            fs::path canon = fs::weakly_canonical(p, cec);
            std::string key = to_lower_ascii((cec ? p.lexically_normal() : canon).u8string());
            if (seen.count(key)) return;
            DiscoveredModelInfo info;
            if (inspect_manifest(p, info)) {
                seen.insert(key);
                found.push_back(std::move(info));
            }
        };

        for (const auto& root : roots) {
            try_mf(root / "moecher_manifest.json");
            for (const auto& e1 : fs::directory_iterator(root, fs::directory_options::skip_permission_denied, ec)) {
                if (e1.is_regular_file(ec)) {
                    try_mf(e1.path());
                } else if (e1.is_directory(ec)) {
                    for (const auto& e2 : fs::directory_iterator(e1.path(), fs::directory_options::skip_permission_denied, ec)) {
                        if (e2.is_regular_file(ec)) try_mf(e2.path());
                    }
                }
            }
        }

        std::sort(found.begin(), found.end(), [](const DiscoveredModelInfo& a, const DiscoveredModelInfo& b) {
            return to_lower_ascii(a.name) < to_lower_ascii(b.name);
        });
        discovered_models_ = std::move(found);
        rebuild_quick_switch_menu();
    }

    std::string display_name_for_manifest(const std::string& mf) const {
        std::string low = to_lower_ascii(mf);
        for (const auto& m : discovered_models_) {
            if (to_lower_ascii(m.manifest) == low) return m.name;
        }
        return fs::u8path(mf).parent_path().filename().u8string();
    }

    // --------------------------------------------------------------------------
    //  Modern Dark Top Bar, Rounded Dark Popup Menus & System Tray
    // --------------------------------------------------------------------------
    int window_dpi() const {
        if (hwnd_) {
            UINT d = GetDpiForWindow(hwnd_);
            if (d > 0) return (int)d;
        }
        return 96;
    }

    int dp(int px) const {
        return MulDiv(px, window_dpi(), 96);
    }

    int topbar_height_px() const {
        return dp(38);
    }

    void refresh_topbar() {
        if (!hwnd_) return;
        RECT r{0, 0, 10000, topbar_height_px() + 2};
        InvalidateRect(hwnd_, &r, FALSE);
    }

    void rebuild_quick_switch_menu() {
        refresh_topbar();
    }

    std::vector<ModernMenuItem> build_menu_items_for(int menu_id) const {
        std::vector<ModernMenuItem> items;
        auto add = [&](UINT id, const wchar_t* lbl, const wchar_t* sc = L"", bool en = true, bool chk = false, bool dng = false) {
            ModernMenuItem it;
            it.cmd_id = id;
            it.label = lbl;
            it.right_text = sc;
            it.enabled = en;
            it.checked = chk;
            it.danger = dng;
            items.push_back(std::move(it));
        };
        auto sep = [&]() {
            ModernMenuItem it;
            it.separator = true;
            items.push_back(std::move(it));
        };
        auto hdr = [&](const std::wstring& txt) {
            ModernMenuItem it;
            it.header = true;
            it.enabled = false;
            it.label = txt;
            items.push_back(std::move(it));
        };

        if (menu_id == 0) { // Minnie
            add(IDM_SHOW_HUB, L"Model Hub & Agentic Permissions...", L"Ctrl+M", true, showing_hub_);
            add(IDM_ADD_MODEL_FOLDER, L"Add Existing Model Folder...", L"Ctrl+O");
            add(IDM_CHOOSE_WORKSPACE, L"Choose Workspace Sandbox Folder...");
            sep();
            add(IDM_ABOUT, L"About Minnie (MinnieTheMoEcher)");
            add(IDM_HIDE_TO_TRAY, L"Hide Minnie to System Tray", L"Ctrl+W");
            sep();
            add(IDM_QUIT_APP, L"Quit Minnie", L"Ctrl+Q", true, false, true);
        } else if (menu_id == 1) { // Moecher Server
            add(IDM_SHOW_WORKBENCH, L"Open Active Chat Workbench", L"Ctrl+1", engine_ready_, engine_ready_ && !showing_hub_);
            add(IDM_SHOW_HUB, L"Configure Agentic & Tooling Mode...", L"Ctrl+2");
            add(IDM_OPEN_IN_BROWSER, L"Open Workbench in Default Browser", L"Ctrl+B", engine_ready_);
            add(IDM_RELOAD_VIEW, L"Reload Current View", L"F5");
            sep();
            add(IDM_OPEN_WORKSPACE, L"Open Workspace Folder in Explorer");
            add(IDM_OPEN_MODELS, L"Open Models Folder in Explorer");
            add(IDM_VIEW_LOG, L"View Moecher Engine Log (moecher.log)", L"Ctrl+L");
            sep();
            add(IDM_STOP_SERVER, L"Stop Active Moecher Server", L"", engine_ready_ || is_engine_running(), false, true);
        } else if (menu_id == 2) { // Switch Model
            if (discovered_models_.empty()) {
                add(IDM_SHOW_HUB, L"No local models found — open Model Hub...", L"Ctrl+M");
            } else {
                hdr(L"INSTALLED LOCAL MODELS");
                size_t lim = std::min<size_t>(discovered_models_.size(), IDM_QUICK_SWITCH_MAX - IDM_QUICK_SWITCH_BASE + 1);
                for (size_t i = 0; i < lim; ++i) {
                    const auto& m = discovered_models_[i];
                    wchar_t sz_buf[64];
                    swprintf_s(sz_buf, L"%.1f GB", m.size_gb);
                    bool active = engine_ready_ && to_lower_ascii(active_manifest_path_) == to_lower_ascii(m.manifest);
                    add(IDM_QUICK_SWITCH_BASE + (UINT)i, utf8_to_wide(m.name).c_str(), sz_buf, true, active);
                }
                sep();
                add(IDM_ADD_MODEL_FOLDER, L"+ Add Existing Model Folder...", L"Ctrl+O");
            }
        } else if (menu_id == 3) { // Window
            add(IDM_WIN_MINIMIZE, L"Minimize Window");
            add(IDM_WIN_MAX_RESTORE, IsZoomed(hwnd_) ? L"Restore Window Size" : L"Maximize Window");
            sep();
            add(IDM_HIDE_TO_TRAY, L"Close Window (Keep Moecher in System Tray)", L"Ctrl+W");
        } else if (menu_id == 99) { // System Tray Menu
            if (engine_ready_) {
                hdr(L"\u25CF " + utf8_to_wide(active_model_name_) + L" (127.0.0.1:" + std::to_wstring(active_port_) + L")");
            } else if (is_engine_running()) {
                hdr(L"\u25D0 Starting " + utf8_to_wide(active_model_name_) + L"...");
            } else {
                hdr(L"\u25CB Moecher Server Idle");
            }
            hdr(utf8_to_wide(security_summary_label()));
            sep();
            add(IDM_SHOW_WINDOW, L"Show Minnie Window");
            add(IDM_SHOW_WORKBENCH, L"Open Active Workbench", L"", engine_ready_);
            add(IDM_OPEN_IN_BROWSER, L"Open Web UI in Browser", L"", engine_ready_);
            add(IDM_SHOW_HUB, L"Model Hub & Agentic Permissions...");
            if (!discovered_models_.empty()) {
                sep();
                hdr(L"QUICK SWITCH LOCAL MODEL");
                size_t lim = std::min<size_t>(discovered_models_.size(), 8);
                for (size_t i = 0; i < lim; ++i) {
                    const auto& m = discovered_models_[i];
                    wchar_t sz_buf[64];
                    swprintf_s(sz_buf, L"%.1f GB", m.size_gb);
                    bool active = engine_ready_ && to_lower_ascii(active_manifest_path_) == to_lower_ascii(m.manifest);
                    add(IDM_QUICK_SWITCH_BASE + (UINT)i, utf8_to_wide(m.name).c_str(), sz_buf, true, active);
                }
            }
            sep();
            add(IDM_OPEN_WORKSPACE, L"Open Workspace Folder");
            add(IDM_OPEN_MODELS, L"Open Models Folder");
            add(IDM_VIEW_LOG, L"View Moecher Engine Log");
            add(IDM_STOP_SERVER, L"Stop Moecher Server", L"", engine_ready_ || is_engine_running(), false, true);
            sep();
            add(IDM_QUIT_APP, L"Quit Minnie", L"", true, false, true);
        }
        return items;
    }

    void close_popup_menu() {
        if (popup_hwnd_) {
            closed_menu_id_ = open_menu_id_;
            last_popup_close_tick_ = GetTickCount64();
            HWND ph = popup_hwnd_;
            popup_hwnd_ = nullptr;
            open_menu_id_ = -1;
            popup_hover_idx_ = -1;
            DestroyWindow(ph);
            refresh_topbar();
        }
    }

    void open_modern_popup(int menu_id, int screen_x, int screen_y, bool anchor_bottom = false) {
        close_popup_menu();
        popup_items_ = build_menu_items_for(menu_id);
        if (popup_items_.empty()) return;

        open_menu_id_ = menu_id;
        popup_hover_idx_ = -1;
        popup_item_rects_.clear();
        popup_item_rects_.resize(popup_items_.size(), RECT{});

        const float scale = (float)window_dpi() / 96.0f;
        const int pad_x = dp(6);
        const int pad_y = dp(6);
        const int row_h = dp(31);
        const int hdr_h = dp(24);
        const int sep_h = dp(9);

        // Measure ideal popup width
        HDC hdc = GetDC(hwnd_);
        float max_w = (float)dp(230);
        {
            Gdiplus::Graphics g(hdc);
            Gdiplus::Font font_lbl(L"Segoe UI Semibold", 9.5f, Gdiplus::FontStyleBold, Gdiplus::UnitPoint);
            Gdiplus::Font font_hdr(L"Segoe UI Semibold", 8.0f, Gdiplus::FontStyleBold, Gdiplus::UnitPoint);
            for (const auto& it : popup_items_) {
                if (it.separator) continue;
                Gdiplus::RectF b1, b2;
                g.MeasureString(it.label.c_str(), -1, it.header ? &font_hdr : &font_lbl, Gdiplus::PointF(0, 0), &b1);
                if (!it.right_text.empty()) {
                    g.MeasureString(it.right_text.c_str(), -1, &font_lbl, Gdiplus::PointF(0, 0), &b2);
                }
                float w = b1.Width + b2.Width + (it.header ? 40.0f : 116.0f) * scale;
                if (w > max_w) max_w = w;
            }
        }
        ReleaseDC(hwnd_, hdc);

        int pop_w = std::min(dp(500), (int)std::ceil(max_w));
        int cur_y = pad_y;
        for (size_t i = 0; i < popup_items_.size(); ++i) {
            const auto& it = popup_items_[i];
            int h = it.separator ? sep_h : (it.header ? hdr_h : row_h);
            popup_item_rects_[i] = RECT{pad_x, cur_y, pop_w - pad_x, cur_y + h};
            cur_y += h;
        }
        int pop_h = cur_y + pad_y;

        if (anchor_bottom) {
            screen_y -= pop_h;
        }

        // Clamp inside target monitor work area
        POINT anchor_pt{screen_x, screen_y};
        HMONITOR mon = MonitorFromPoint(anchor_pt, MONITOR_DEFAULTTONEAREST);
        MONITORINFO mi{};
        mi.cbSize = sizeof(mi);
        if (GetMonitorInfoW(mon, &mi)) {
            if (screen_x + pop_w > mi.rcWork.right - 6) screen_x = mi.rcWork.right - pop_w - 6;
            if (screen_x < mi.rcWork.left + 6) screen_x = mi.rcWork.left + 6;
            if (screen_y + pop_h > mi.rcWork.bottom - 6) screen_y = mi.rcWork.bottom - pop_h - 6;
            if (screen_y < mi.rcWork.top + 6) screen_y = mi.rcWork.top + 6;
        }

        popup_hwnd_ = CreateWindowExW(
            WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
            kPopupClassName,
            L"",
            WS_POPUP,
            screen_x, screen_y, pop_w, pop_h,
            hwnd_, nullptr, hinst_, this);
        if (!popup_hwnd_) {
            open_menu_id_ = -1;
            return;
        }

        BOOL dark = TRUE;
        DwmSetWindowAttribute(popup_hwnd_, 20 /*DWMWA_USE_IMMERSIVE_DARK_MODE*/, &dark, sizeof(dark));
        DWORD corner = 2; // DWMWCP_ROUND
        DwmSetWindowAttribute(popup_hwnd_, 33 /*DWMWA_WINDOW_CORNER_PREFERENCE*/, &corner, sizeof(corner));
        COLORREF border_col = RGB(45, 55, 83);
        DwmSetWindowAttribute(popup_hwnd_, 34 /*DWMWA_BORDER_COLOR*/, &border_col, sizeof(border_col));

        ShowWindow(popup_hwnd_, SW_SHOW);
        SetForegroundWindow(popup_hwnd_);
        SetFocus(popup_hwnd_);
        refresh_topbar();
    }

    void paint_popup_menu(HWND phwnd) {
        PAINTSTRUCT ps{};
        HDC hdc = BeginPaint(phwnd, &ps);
        RECT rc{};
        GetClientRect(phwnd, &rc);
        int w = rc.right - rc.left;
        int h = rc.bottom - rc.top;
        if (w <= 0 || h <= 0) {
            EndPaint(phwnd, &ps);
            return;
        }

        HDC mem_dc = CreateCompatibleDC(hdc);
        HBITMAP mem_bmp = CreateCompatibleBitmap(hdc, w, h);
        HGDIOBJ old_bmp = SelectObject(mem_dc, mem_bmp);

        {
            Gdiplus::Graphics g(mem_dc);
            g.SetSmoothingMode(Gdiplus::SmoothingModeAntiAlias);
            g.SetTextRenderingHint(Gdiplus::TextRenderingHintClearTypeGridFit);

            Gdiplus::SolidBrush bg_brush(Gdiplus::Color(255, 20, 24, 36));
            g.FillRectangle(&bg_brush, 0, 0, w, h);

            Gdiplus::Pen border_pen(Gdiplus::Color(255, 46, 56, 84), 1.0f);
            g.DrawRectangle(&border_pen, 0, 0, w - 1, h - 1);

            Gdiplus::Font font_lbl(L"Segoe UI", 9.5f, Gdiplus::FontStyleRegular, Gdiplus::UnitPoint);
            Gdiplus::Font font_chk(L"Segoe UI Semibold", 9.5f, Gdiplus::FontStyleBold, Gdiplus::UnitPoint);
            Gdiplus::Font font_hdr(L"Segoe UI Semibold", 8.0f, Gdiplus::FontStyleBold, Gdiplus::UnitPoint);
            Gdiplus::Font font_rt(L"Segoe UI", 8.5f, Gdiplus::FontStyleRegular, Gdiplus::UnitPoint);

            Gdiplus::StringFormat sf_left;
            sf_left.SetAlignment(Gdiplus::StringAlignmentNear);
            sf_left.SetLineAlignment(Gdiplus::StringAlignmentCenter);
            sf_left.SetFormatFlags(Gdiplus::StringFormatFlagsNoWrap);
            sf_left.SetTrimming(Gdiplus::StringTrimmingEllipsisCharacter);

            Gdiplus::StringFormat sf_right;
            sf_right.SetAlignment(Gdiplus::StringAlignmentFar);
            sf_right.SetLineAlignment(Gdiplus::StringAlignmentCenter);
            sf_right.SetFormatFlags(Gdiplus::StringFormatFlagsNoWrap);

            for (size_t i = 0; i < popup_items_.size() && i < popup_item_rects_.size(); ++i) {
                const auto& it = popup_items_[i];
                const RECT& ir = popup_item_rects_[i];
                if (it.separator) {
                    int sy = (ir.top + ir.bottom) / 2;
                    Gdiplus::Pen sp(Gdiplus::Color(255, 36, 43, 64), 1.0f);
                    g.DrawLine(&sp, ir.left + dp(6), sy, ir.right - dp(6), sy);
                    continue;
                }
                if (it.header) {
                    Gdiplus::SolidBrush hb(Gdiplus::Color(255, 148, 163, 184));
                    Gdiplus::RectF hr((float)(ir.left + dp(10)), (float)ir.top, (float)(ir.right - ir.left - dp(16)), (float)(ir.bottom - ir.top));
                    g.DrawString(it.label.c_str(), -1, &font_hdr, hr, &sf_left, &hb);
                    continue;
                }

                bool hov = ((int)i == popup_hover_idx_) && it.enabled;
                if (hov) {
                    Gdiplus::GraphicsPath hp;
                    Gdiplus::RectF hrf((float)ir.left, (float)ir.top, (float)(ir.right - ir.left), (float)(ir.bottom - ir.top));
                    add_rounded_rect(hp, hrf, (float)dp(6));
                    Gdiplus::SolidBrush hfill(it.danger ? Gdiplus::Color(48, 239, 68, 68) : Gdiplus::Color(255, 35, 42, 66));
                    Gdiplus::Pen hpen(it.danger ? Gdiplus::Color(150, 220, 38, 38) : Gdiplus::Color(180, 79, 92, 138), 1.0f);
                    g.FillPath(&hfill, &hp);
                    g.DrawPath(&hpen, &hp);
                }

                if (it.checked) {
                    float dot_r = (float)dp(4);
                    float cx = (float)(ir.left + dp(12));
                    float cy = (float)(ir.top + ir.bottom) * 0.5f;
                    Gdiplus::SolidBrush glow_b(Gdiplus::Color(70, 16, 185, 129));
                    g.FillEllipse(&glow_b, cx - dot_r * 1.6f, cy - dot_r * 1.6f, dot_r * 3.2f, dot_r * 3.2f);
                    Gdiplus::SolidBrush dot_b(Gdiplus::Color(255, 52, 211, 153));
                    g.FillEllipse(&dot_b, cx - dot_r, cy - dot_r, dot_r * 2.0f, dot_r * 2.0f);
                }

                Gdiplus::Color txt_col = !it.enabled
                    ? Gdiplus::Color(255, 86, 98, 124)
                    : (it.danger && hov
                        ? Gdiplus::Color(255, 254, 202, 202)
                        : (it.danger
                            ? Gdiplus::Color(255, 248, 165, 165)
                            : (it.checked ? Gdiplus::Color(255, 167, 243, 208) : Gdiplus::Color(255, 238, 242, 255))));

                Gdiplus::SolidBrush tb(txt_col);
                float left_pad = (float)(ir.left + dp(24));
                float right_pad = (float)(ir.right - dp(10));
                float right_reserve = it.right_text.empty() ? 0.0f : (float)dp(64);
                Gdiplus::RectF lr(left_pad, (float)ir.top, std::max(10.0f, right_pad - left_pad - right_reserve), (float)(ir.bottom - ir.top));
                g.DrawString(it.label.c_str(), -1, it.checked ? &font_chk : &font_lbl, lr, &sf_left, &tb);

                if (!it.right_text.empty()) {
                    Gdiplus::SolidBrush rb(hov ? Gdiplus::Color(255, 165, 180, 252) : Gdiplus::Color(255, 116, 130, 158));
                    Gdiplus::RectF rr(right_pad - (float)dp(80), (float)ir.top, (float)dp(80), (float)(ir.bottom - ir.top));
                    g.DrawString(it.right_text.c_str(), -1, &font_rt, rr, &sf_right, &rb);
                }
            }
        }

        BitBlt(hdc, 0, 0, w, h, mem_dc, 0, 0, SRCCOPY);
        SelectObject(mem_dc, old_bmp);
        DeleteObject(mem_bmp);
        DeleteDC(mem_dc);
        EndPaint(phwnd, &ps);
    }

    static LRESULT CALLBACK StaticPopupWndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        MoecherWinLauncher* self = nullptr;
        if (msg == WM_NCCREATE) {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
            self = static_cast<MoecherWinLauncher*>(cs->lpCreateParams);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        } else {
            self = reinterpret_cast<MoecherWinLauncher*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        }
        return self ? self->popup_wnd_proc(hwnd, msg, wp, lp) : DefWindowProcW(hwnd, msg, wp, lp);
    }

    LRESULT popup_wnd_proc(HWND phwnd, UINT msg, WPARAM wp, LPARAM lp) {
        switch (msg) {
            case WM_ERASEBKGND:
                return 1;
            case WM_PAINT:
                paint_popup_menu(phwnd);
                return 0;
            case WM_MOUSEMOVE: {
                if (!popup_tracking_mouse_) {
                    TRACKMOUSEEVENT tme{sizeof(tme), TME_LEAVE, phwnd, 0};
                    TrackMouseEvent(&tme);
                    popup_tracking_mouse_ = true;
                }
                POINT pt{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
                int hit = -1;
                for (size_t i = 0; i < popup_items_.size() && i < popup_item_rects_.size(); ++i) {
                    const auto& it = popup_items_[i];
                    if (!it.separator && !it.header && it.enabled && PtInRect(&popup_item_rects_[i], pt)) {
                        hit = (int)i;
                        break;
                    }
                }
                if (hit != popup_hover_idx_) {
                    popup_hover_idx_ = hit;
                    InvalidateRect(phwnd, nullptr, FALSE);
                }
                SetCursor(LoadCursorW(nullptr, hit >= 0 ? IDC_HAND : IDC_ARROW));
                return 0;
            }
            case WM_MOUSELEAVE:
                popup_tracking_mouse_ = false;
                if (popup_hover_idx_ != -1) {
                    popup_hover_idx_ = -1;
                    InvalidateRect(phwnd, nullptr, FALSE);
                }
                return 0;
            case WM_LBUTTONDOWN:
            case WM_LBUTTONUP: {
                POINT pt{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
                for (size_t i = 0; i < popup_items_.size() && i < popup_item_rects_.size(); ++i) {
                    const auto& it = popup_items_[i];
                    if (!it.separator && !it.header && it.enabled && PtInRect(&popup_item_rects_[i], pt)) {
                        if (msg == WM_LBUTTONUP) {
                            UINT cmd = it.cmd_id;
                            close_popup_menu();
                            if (cmd != 0) PostMessageW(hwnd_, WM_COMMAND, cmd, 0);
                        }
                        return 0;
                    }
                }
                return 0;
            }
            case WM_KEYDOWN: {
                if (wp == VK_ESCAPE) {
                    close_popup_menu();
                    return 0;
                }
                if (wp == VK_DOWN || wp == VK_UP) {
                    int n = (int)popup_items_.size();
                    if (n > 0) {
                        int step = (wp == VK_DOWN) ? 1 : -1;
                        int idx = popup_hover_idx_;
                        for (int tries = 0; tries < n; ++tries) {
                            idx = (idx + step + n) % n;
                            if (!popup_items_[idx].separator && !popup_items_[idx].header && popup_items_[idx].enabled) {
                                popup_hover_idx_ = idx;
                                InvalidateRect(phwnd, nullptr, FALSE);
                                break;
                            }
                        }
                    }
                    return 0;
                }
                if (wp == VK_RETURN && popup_hover_idx_ >= 0 && popup_hover_idx_ < (int)popup_items_.size()) {
                    const auto& it = popup_items_[popup_hover_idx_];
                    if (!it.separator && !it.header && it.enabled && it.cmd_id != 0) {
                        UINT cmd = it.cmd_id;
                        close_popup_menu();
                        PostMessageW(hwnd_, WM_COMMAND, cmd, 0);
                    }
                    return 0;
                }
                break;
            }
            case WM_ACTIVATE:
                if (LOWORD(wp) == WA_INACTIVE && popup_hwnd_ == phwnd) {
                    close_popup_menu();
                    return 0;
                }
                break;
        }
        return DefWindowProcW(phwnd, msg, wp, lp);
    }

    void paint_top_bar() {
        PAINTSTRUCT ps{};
        HDC hdc = BeginPaint(hwnd_, &ps);
        RECT client_rc{};
        GetClientRect(hwnd_, &client_rc);
        int w = client_rc.right - client_rc.left;
        int tbh = topbar_height_px();
        if (w <= 0 || tbh <= 0) {
            EndPaint(hwnd_, &ps);
            return;
        }

        HDC mem_dc = CreateCompatibleDC(hdc);
        HBITMAP mem_bmp = CreateCompatibleBitmap(hdc, w, tbh);
        HGDIOBJ old_bmp = SelectObject(mem_dc, mem_bmp);

        topbar_pills_.clear();

        {
            Gdiplus::Graphics g(mem_dc);
            g.SetSmoothingMode(Gdiplus::SmoothingModeAntiAlias);
            g.SetTextRenderingHint(Gdiplus::TextRenderingHintClearTypeGridFit);

            // Sleek dark #0b0d14 header bar + subtle bottom hairline
            Gdiplus::SolidBrush bar_bg(Gdiplus::Color(255, 11, 13, 20));
            g.FillRectangle(&bar_bg, 0, 0, w, tbh);
            Gdiplus::Pen line_pen(Gdiplus::Color(255, 34, 41, 61), 1.0f);
            g.DrawLine(&line_pen, 0, tbh - 1, w, tbh - 1);

            Gdiplus::Font font_menu(L"Segoe UI Semibold", 9.25f, Gdiplus::FontStyleBold, Gdiplus::UnitPoint);
            Gdiplus::Font font_pill(L"Segoe UI Semibold", 8.5f, Gdiplus::FontStyleBold, Gdiplus::UnitPoint);

            Gdiplus::StringFormat sf_center;
            sf_center.SetAlignment(Gdiplus::StringAlignmentNear);
            sf_center.SetLineAlignment(Gdiplus::StringAlignmentCenter);
            sf_center.SetFormatFlags(Gdiplus::StringFormatFlagsNoWrap);

            const int pill_h = dp(26);
            const int pill_y = (tbh - pill_h) / 2;
            int cur_x = dp(10);

            // Draw mini glowing Minnie M.O.E fox-ears glyph in top-left of toolbar
            {
                float gx = (float)cur_x;
                float gy = (float)pill_y + (float)dp(3);
                float gs = (float)dp(20);
                Gdiplus::Pen m_pen(Gdiplus::Color(235, 226, 232, 240), std::max(1.5f, (float)dp(2)));
                m_pen.SetLineJoin(Gdiplus::LineJoinRound);
                Gdiplus::PointF pts[5] = {
                    {gx + gs * 0.14f, gy + gs * 0.90f},
                    {gx + gs * 0.10f, gy + gs * 0.12f},
                    {gx + gs * 0.50f, gy + gs * 0.44f},
                    {gx + gs * 0.90f, gy + gs * 0.12f},
                    {gx + gs * 0.86f, gy + gs * 0.90f}
                };
                g.DrawLines(&m_pen, pts, 5);
                Gdiplus::SolidBrush eye_b(Gdiplus::Color(240, 226, 232, 240));
                g.FillEllipse(&eye_b, gx + gs * 0.28f, gy + gs * 0.48f, gs * 0.16f, gs * 0.36f);
                g.FillEllipse(&eye_b, gx + gs * 0.56f, gy + gs * 0.48f, gs * 0.16f, gs * 0.36f);
                cur_x += dp(28);
            }

            // Left menu triggers (0..3)
            const wchar_t* menu_labels[4] = {
                L"Minnie",
                L"Moecher Server",
                L"Switch Model",
                L"Window"
            };
            for (int i = 0; i < 4; ++i) {
                Gdiplus::RectF mb;
                g.MeasureString(menu_labels[i], -1, &font_menu, Gdiplus::PointF(0, 0), &mb);
                int pw = (int)std::ceil(mb.Width) + dp(26);
                RECT pr{cur_x, pill_y, cur_x + pw, pill_y + pill_h};
                topbar_pills_.push_back({i, pr});

                bool is_open = (open_menu_id_ == i);
                bool is_hov  = (hovered_pill_id_ == i);
                if (is_open || is_hov) {
                    Gdiplus::GraphicsPath gp;
                    add_rounded_rect(gp, Gdiplus::RectF((float)pr.left, (float)pr.top, (float)pw, (float)pill_h), (float)dp(6));
                    Gdiplus::SolidBrush pf(is_open ? Gdiplus::Color(56, 124, 58, 237) : Gdiplus::Color(255, 28, 34, 52));
                    Gdiplus::Pen pp(is_open ? Gdiplus::Color(210, 139, 92, 246) : Gdiplus::Color(180, 58, 69, 102), 1.0f);
                    g.FillPath(&pf, &gp);
                    g.DrawPath(&pp, &gp);
                }

                Gdiplus::SolidBrush tb((is_open || is_hov) ? Gdiplus::Color(255, 248, 250, 255) : Gdiplus::Color(255, 203, 213, 225));
                Gdiplus::RectF tr((float)(pr.left + dp(9)), (float)pr.top, (float)(pw - dp(18)), (float)pill_h);
                g.DrawString(menu_labels[i], -1, &font_menu, tr, &sf_center, &tb);

                // Crisp vector chevron
                float cx = (float)(pr.right - dp(12));
                float cy = (float)(pr.top + pill_h * 0.52f);
                float cs = (float)dp(3);
                Gdiplus::Pen chev_pen((is_open || is_hov) ? Gdiplus::Color(255, 199, 210, 254) : Gdiplus::Color(255, 124, 138, 165), 1.4f);
                Gdiplus::PointF cpts[3] = {{cx - cs, cy - cs * 0.5f}, {cx, cy + cs * 0.6f}, {cx + cs, cy - cs * 0.5f}};
                g.DrawLines(&chev_pen, cpts, 3);

                cur_x += pw + dp(4);
            }

            // Right-aligned interactive status & view-toggle pills
            int right_x = w - dp(10);

            auto draw_right_pill = [&](int id, const std::wstring& text, Gdiplus::Color fill_c, Gdiplus::Color border_c, Gdiplus::Color text_c, bool with_dot, Gdiplus::Color dot_c) {
                Gdiplus::RectF mb;
                g.MeasureString(text.c_str(), -1, &font_pill, Gdiplus::PointF(0, 0), &mb);
                int dot_extra = with_dot ? dp(14) : 0;
                int pw = (int)std::ceil(mb.Width) + dp(18) + dot_extra;
                if (right_x - pw < cur_x + dp(12)) return;
                RECT pr{right_x - pw, pill_y, right_x, pill_y + pill_h};
                topbar_pills_.push_back({id, pr});

                bool hov = (hovered_pill_id_ == id);
                Gdiplus::GraphicsPath gp;
                add_rounded_rect(gp, Gdiplus::RectF((float)pr.left, (float)pr.top, (float)pw, (float)pill_h), (float)dp(13));
                Gdiplus::Color fc = hov
                    ? Gdiplus::Color((BYTE)std::min(255, (int)fill_c.GetA() + 28), fill_c.GetR(), fill_c.GetG(), fill_c.GetB())
                    : fill_c;
                Gdiplus::SolidBrush pf(fc);
                Gdiplus::Pen pp(border_c, 1.0f);
                g.FillPath(&pf, &gp);
                g.DrawPath(&pp, &gp);

                float tx = (float)(pr.left + dp(9));
                if (with_dot) {
                    float dr = (float)dp(3);
                    float dcx = tx + dr + (float)dp(1);
                    float dcy = (float)pr.top + (float)pill_h * 0.5f;
                    Gdiplus::SolidBrush db(dot_c);
                    g.FillEllipse(&db, dcx - dr, dcy - dr, dr * 2.0f, dr * 2.0f);
                    tx += (float)dp(13);
                }

                Gdiplus::SolidBrush tb(text_c);
                Gdiplus::RectF tr(tx, (float)pr.top, (float)(pr.right - (int)tx - dp(6)), (float)pill_h);
                g.DrawString(text.c_str(), -1, &font_pill, tr, &sf_center, &tb);

                right_x -= (pw + dp(6));
            };

            // 1. Primary View Toggle Pill (when server is running)
            if (engine_ready_) {
                if (!showing_hub_) {
                    draw_right_pill(
                        12, L"Model Hub",
                        Gdiplus::Color(48, 124, 58, 237),
                        Gdiplus::Color(190, 139, 92, 246),
                        Gdiplus::Color(255, 224, 231, 255),
                        false, Gdiplus::Color());
                } else {
                    draw_right_pill(
                        12, L"Workbench \u2192",
                        Gdiplus::Color(46, 16, 185, 129),
                        Gdiplus::Color(190, 5, 150, 105),
                        Gdiplus::Color(255, 167, 243, 208),
                        false, Gdiplus::Color());
                }
            }

            // 2. Runtime Status Pill
            if (engine_ready_) {
                std::string short_nm = active_model_name_;
                if (short_nm.size() > 26) short_nm = short_nm.substr(0, 24) + "..";
                std::wstring st_txt = utf8_to_wide(short_nm) + L"  :" + std::to_wstring(active_port_);
                draw_right_pill(
                    11, st_txt,
                    Gdiplus::Color(34, 16, 185, 129),
                    Gdiplus::Color(150, 5, 150, 105),
                    Gdiplus::Color(255, 167, 243, 208),
                    true, Gdiplus::Color(255, 52, 211, 153));
            } else if (is_engine_running()) {
                draw_right_pill(
                    11, L"Starting Moecher...",
                    Gdiplus::Color(38, 245, 158, 11),
                    Gdiplus::Color(160, 217, 119, 6),
                    Gdiplus::Color(255, 253, 230, 138),
                    true, Gdiplus::Color(255, 251, 191, 36));
            } else {
                draw_right_pill(
                    11, L"Moecher Idle",
                    Gdiplus::Color(255, 22, 27, 41),
                    Gdiplus::Color(255, 44, 53, 78),
                    Gdiplus::Color(255, 148, 163, 184),
                    true, Gdiplus::Color(255, 100, 116, 139));
            }

            // 3. Security Mode Pill
            if (allow_host_exec_ || headless_browsing_) {
                draw_right_pill(
                    10, L"Host Exec",
                    Gdiplus::Color(46, 239, 68, 68),
                    Gdiplus::Color(185, 220, 38, 38),
                    Gdiplus::Color(255, 252, 165, 165),
                    true, Gdiplus::Color(255, 248, 113, 113));
            } else if (allow_file_write_) {
                draw_right_pill(
                    10, L"Workspace Write",
                    Gdiplus::Color(40, 245, 158, 11),
                    Gdiplus::Color(175, 217, 119, 6),
                    Gdiplus::Color(255, 252, 211, 77),
                    true, Gdiplus::Color(255, 251, 191, 36));
            } else if (enable_tools_ || agentic_mode_) {
                draw_right_pill(
                    10, agentic_mode_ ? L"Agentic Mode" : L"Tools Enabled",
                    Gdiplus::Color(40, 59, 130, 246),
                    Gdiplus::Color(175, 37, 99, 235),
                    Gdiplus::Color(255, 147, 197, 253),
                    true, Gdiplus::Color(255, 96, 165, 250));
            } else {
                draw_right_pill(
                    10, L"Safe Mode",
                    Gdiplus::Color(28, 16, 185, 129),
                    Gdiplus::Color(120, 5, 150, 105),
                    Gdiplus::Color(255, 110, 231, 183),
                    true, Gdiplus::Color(255, 52, 211, 153));
            }
        }

        BitBlt(hdc, 0, 0, w, tbh, mem_dc, 0, 0, SRCCOPY);
        SelectObject(mem_dc, old_bmp);
        DeleteObject(mem_bmp);
        DeleteDC(mem_dc);
        EndPaint(hwnd_, &ps);
    }

    int hit_test_topbar_pill(POINT pt) const {
        for (const auto& p : topbar_pills_) {
            if (PtInRect(&p.rc, pt)) return p.id;
        }
        return -1;
    }

    void trigger_topbar_menu(int pill_id) {
        for (const auto& p : topbar_pills_) {
            if (p.id == pill_id) {
                POINT pt{p.rc.left, p.rc.bottom + dp(3)};
                ClientToScreen(hwnd_, &pt);
                open_modern_popup(pill_id, pt.x, pt.y, false);
                return;
            }
        }
    }

    bool create_main_window() {
        app_icon_ = LoadIconW(hinst_, L"IDI_ICON1");
        if (!app_icon_) app_icon_ = LoadIconW(hinst_, MAKEINTRESOURCEW(1));
        if (!app_icon_) app_icon_ = LoadIconW(nullptr, IDI_APPLICATION);

        WNDCLASSEXW wc{};
        wc.cbSize        = sizeof(wc);
        wc.style         = CS_HREDRAW | CS_VREDRAW;
        wc.lpfnWndProc   = &MoecherWinLauncher::StaticWndProc;
        wc.hInstance     = hinst_;
        wc.hIcon         = app_icon_;
        wc.hIconSm       = app_icon_;
        wc.hCursor       = LoadCursorW(nullptr, IDC_ARROW);
        wc.hbrBackground = CreateSolidBrush(RGB(14, 16, 23));
        wc.lpszClassName = kWndClassName;
        RegisterClassExW(&wc);

        WNDCLASSEXW pwc{};
        pwc.cbSize        = sizeof(pwc);
        pwc.style         = CS_HREDRAW | CS_VREDRAW | CS_DROPSHADOW;
        pwc.lpfnWndProc   = &MoecherWinLauncher::StaticPopupWndProc;
        pwc.hInstance     = hinst_;
        pwc.hCursor       = LoadCursorW(nullptr, IDC_ARROW);
        pwc.hbrBackground = CreateSolidBrush(RGB(20, 24, 36));
        pwc.lpszClassName = kPopupClassName;
        RegisterClassExW(&pwc);

        int scr_w = GetSystemMetrics(SM_CXSCREEN);
        int scr_h = GetSystemMetrics(SM_CYSCREEN);
        int w = std::min(1360, std::max(960, scr_w - 80));
        int h = std::min(880, std::max(680, scr_h - 80));
        int x = (scr_w - w) / 2;
        int y = (scr_h - h) / 2;

        std::wstring title = hw_.is_amd
            ? L"Minnie — Moecher AMD HIP AI Workbench"
            : L"Minnie — Moecher NVIDIA CUDA AI Workbench";

        // No legacy white Win32 HMENU bar (nullptr)! We draw a modern dark Fluent/macOS-style top bar instead.
        hwnd_ = CreateWindowExW(
            0, kWndClassName, title.c_str(),
            WS_OVERLAPPEDWINDOW,
            x, y, w, h,
            nullptr, nullptr, hinst_, this);
        if (!hwnd_) return false;

        // Enable Windows 10/11 immersive dark titlebar & seamless #0b0d14 caption color
        BOOL use_dark = TRUE;
        DwmSetWindowAttribute(hwnd_, 20 /*DWMWA_USE_IMMERSIVE_DARK_MODE*/, &use_dark, sizeof(use_dark));
        COLORREF caption_col = RGB(11, 13, 20);
        DwmSetWindowAttribute(hwnd_, 35 /*DWMWA_CAPTION_COLOR*/, &caption_col, sizeof(caption_col));
        COLORREF text_col = RGB(226, 232, 240);
        DwmSetWindowAttribute(hwnd_, 36 /*DWMWA_TEXT_COLOR*/, &text_col, sizeof(text_col));

        ShowWindow(hwnd_, SW_SHOW);
        ShowWindow(hwnd_, SW_SHOWNORMAL);
        SetForegroundWindow(hwnd_);
        UpdateWindow(hwnd_);
        return true;
    }

    void setup_tray_icon() {
        nid_ = {};
        nid_.cbSize           = sizeof(nid_);
        nid_.hWnd             = hwnd_;
        nid_.uID              = 1;
        nid_.uFlags           = NIF_ICON | NIF_MESSAGE | NIF_TIP;
        nid_.uCallbackMessage = WM_APP_TRAYICON;
        nid_.hIcon            = app_icon_;
        wcscpy_s(nid_.szTip, L"Minnie — Moecher Local AI Runtime");
        tray_added_ = (Shell_NotifyIconW(NIM_ADD, &nid_) == TRUE);
    }

    void update_tray_tooltip() {
        if (!tray_added_) return;
        std::wstring tip = L"Minnie";
        if (engine_ready_) {
            tip += L" — " + utf8_to_wide(active_model_name_);
            if (allow_host_exec_ || headless_browsing_) tip += L" [EXEC]";
            else if (allow_file_write_) tip += L" [WRITE]";
            else if (enable_tools_ || agentic_mode_) tip += L" [TOOLS]";
        } else if (is_engine_running()) {
            tip += L" — Starting Moecher...";
        } else {
            tip += L" — Moecher Idle";
        }
        wcsncpy_s(nid_.szTip, tip.c_str(), _TRUNCATE);
        nid_.uFlags = NIF_TIP;
        Shell_NotifyIconW(NIM_MODIFY, &nid_);
    }

    void remove_tray_icon() {
        if (tray_added_) {
            Shell_NotifyIconW(NIM_DELETE, &nid_);
            tray_added_ = false;
        }
    }

    void show_tray_context_menu() {
        POINT pt{};
        GetCursorPos(&pt);
        open_modern_popup(99, pt.x, pt.y, /*anchor_bottom=*/true);
    }

    // --------------------------------------------------------------------------
    //  WebView2 Setup & JS Bridge
    // --------------------------------------------------------------------------
    void init_webview2() {
        HRESULT hr = CreateCoreWebView2EnvironmentWithOptions(
            nullptr,
            webview_data_dir_.wstring().c_str(),
            nullptr,
            new EnvCompletedHandler([this](HRESULT res, ICoreWebView2Environment* env) -> HRESULT {
                if (FAILED(res) || !env) {
                    prompt_install_webview2();
                    return S_OK;
                }
                webview_env_ = env;
                webview_env_->AddRef();
                webview_env_->CreateCoreWebView2Controller(
                    hwnd_,
                    new ControllerCompletedHandler([this](HRESULT cres, ICoreWebView2Controller* ctrl) -> HRESULT {
                        if (FAILED(cres) || !ctrl) return S_OK;
                        webview_ctrl_ = ctrl;
                        webview_ctrl_->AddRef();
                        webview_ctrl_->get_CoreWebView2(&webview_);

                        // Eliminate startup white flash with dark #0e1017 background
                        ICoreWebView2Controller2* ctrl2 = nullptr;
                        if (SUCCEEDED(webview_ctrl_->QueryInterface(__uuidof(ICoreWebView2Controller2), reinterpret_cast<void**>(&ctrl2))) && ctrl2) {
                            COREWEBVIEW2_COLOR bg{255, 14, 16, 23};
                            ctrl2->put_DefaultBackgroundColor(bg);
                            ctrl2->Release();
                        }

                        ICoreWebView2Settings* settings = nullptr;
                        if (webview_ && SUCCEEDED(webview_->get_Settings(&settings)) && settings) {
                            settings->put_IsScriptEnabled(TRUE);
                            settings->put_IsWebMessageEnabled(TRUE);
                            settings->put_AreDefaultScriptDialogsEnabled(TRUE);
                            settings->put_IsStatusBarEnabled(FALSE);
                            settings->Release();
                        }

                        EventRegistrationToken tok{};
                        if (webview_) {
                            webview_->add_WebMessageReceived(
                                new WebMessageHandler([this](ICoreWebView2*, ICoreWebView2WebMessageReceivedEventArgs* args) -> HRESULT {
                                    LPWSTR raw = nullptr;
                                    if (SUCCEEDED(args->TryGetWebMessageAsString(&raw)) && raw) {
                                        std::string msg_utf8 = wide_to_utf8(raw);
                                        CoTaskMemFree(raw);
                                        on_js_message(msg_utf8);
                                    }
                                    return S_OK;
                                }),
                                &tok);

                            webview_->add_NewWindowRequested(
                                new NewWindowHandler([](ICoreWebView2*, ICoreWebView2NewWindowRequestedEventArgs* args) -> HRESULT {
                                    LPWSTR uri = nullptr;
                                    if (SUCCEEDED(args->get_Uri(&uri)) && uri) {
                                        args->put_Handled(TRUE);
                                        ShellExecuteW(nullptr, L"open", uri, nullptr, nullptr, SW_SHOWNORMAL);
                                        CoTaskMemFree(uri);
                                    }
                                    return S_OK;
                                }),
                                &tok);
                        }

                        webview_ctrl_->add_AcceleratorKeyPressed(
                            new AccelKeyHandler([this](ICoreWebView2Controller*, ICoreWebView2AcceleratorKeyPressedEventArgs* args) -> HRESULT {
                                COREWEBVIEW2_KEY_EVENT_KIND kind{};
                                args->get_KeyEventKind(&kind);
                                if (kind == COREWEBVIEW2_KEY_EVENT_KIND_KEY_DOWN) {
                                    UINT vk = 0;
                                    args->get_VirtualKey(&vk);
                                    bool ctrl_down = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
                                    if (ctrl_down && (vk == 'M' || vk == '2')) {
                                        args->put_Handled(TRUE);
                                        PostMessageW(hwnd_, WM_COMMAND, IDM_SHOW_HUB, 0);
                                    } else if (ctrl_down && vk == '1') {
                                        args->put_Handled(TRUE);
                                        PostMessageW(hwnd_, WM_COMMAND, IDM_SHOW_WORKBENCH, 0);
                                    } else if (ctrl_down && vk == 'O') {
                                        args->put_Handled(TRUE);
                                        PostMessageW(hwnd_, WM_COMMAND, IDM_ADD_MODEL_FOLDER, 0);
                                    } else if (ctrl_down && vk == 'B') {
                                        args->put_Handled(TRUE);
                                        PostMessageW(hwnd_, WM_COMMAND, IDM_OPEN_IN_BROWSER, 0);
                                    } else if (ctrl_down && vk == 'L') {
                                        args->put_Handled(TRUE);
                                        PostMessageW(hwnd_, WM_COMMAND, IDM_VIEW_LOG, 0);
                                    } else if (ctrl_down && vk == 'W') {
                                        args->put_Handled(TRUE);
                                        PostMessageW(hwnd_, WM_COMMAND, IDM_HIDE_TO_TRAY, 0);
                                    } else if (ctrl_down && vk == 'Q') {
                                        args->put_Handled(TRUE);
                                        PostMessageW(hwnd_, WM_COMMAND, IDM_QUIT_APP, 0);
                                    }
                                }
                                return S_OK;
                            }),
                            &tok);

                        resize_webview();
                        webview_ctrl_->put_IsVisible(TRUE);
                        webview_ready_ = true;

                        std::error_code ec;
                        if (auto_launch_last_ && !active_manifest_path_.empty() && fs::is_regular_file(fs::u8path(active_manifest_path_), ec)) {
                            std::string nm = display_name_for_manifest(active_manifest_path_);
                            show_hub_in_webview();
                            start_engine_with_manifest(active_manifest_path_, nm);
                        } else {
                            show_hub_in_webview();
                        }
                        return S_OK;
                    }));
                return S_OK;
            }));

        if (FAILED(hr)) {
            prompt_install_webview2();
        }
    }

    void prompt_install_webview2() {
        int r = MessageBoxW(
            hwnd_,
            L"Microsoft Edge WebView2 Runtime is required to display the MinnieTheMoEcher Workbench UI.\n\n"
            L"Click OK to open Microsoft's official WebView2 Runtime installer page.",
            L"MinnieTheMoEcher — WebView2 Runtime Required",
            MB_ICONINFORMATION | MB_OKCANCEL);
        if (r == IDOK) {
            ShellExecuteW(nullptr, L"open", L"https://go.microsoft.com/fwlink/p/?LinkId=2124703", nullptr, nullptr, SW_SHOWNORMAL);
        }
    }

    void resize_webview() {
        if (!webview_ctrl_ || !hwnd_) return;
        RECT rc{};
        GetClientRect(hwnd_, &rc);
        rc.top = std::min<LONG>(rc.bottom, topbar_height_px());
        webview_ctrl_->put_Bounds(rc);
    }

    bool is_engine_running() const {
        if (!engine_proc_) return false;
        DWORD code = 0;
        return GetExitCodeProcess(engine_proc_, &code) && code == STILL_ACTIVE;
    }

    bool is_download_running() const {
        if (!download_proc_) return false;
        DWORD code = 0;
        return GetExitCodeProcess(download_proc_, &code) && code == STILL_ACTIVE;
    }

    std::string build_hub_state_json() const {
        bool pending_restart = engine_ready_ &&
                               !launched_config_sig_.empty() &&
                               launched_config_sig_ != current_config_signature();

        std::string brand_sub = hw_.is_amd
            ? "Desktop UI & Workbench \xE2\x80\xA2 Powered by Moecher Runtime (AMD RDNA/CDNA HIP + WMMA)"
            : "Desktop UI & Workbench \xE2\x80\xA2 Powered by Moecher Runtime (NVIDIA CUDA + Tensor Cores)";
        std::string hw_label = hw_.gpu_name + " \xE2\x80\xA2 " +
                               std::to_string(hw_.vram_gb) + " GB VRAM \xE2\x80\xA2 " +
                               std::to_string(hw_.ram_gb) + " GB RAM";

        json models_arr = json::array();
        for (const auto& m : discovered_models_) {
            models_arr.push_back({
                {"manifest", m.manifest},
                {"name", m.name},
                {"architecture", m.architecture},
                {"dtype", m.dtype},
                {"sizeGB", m.size_gb},
                {"vision", m.vision}
            });
        }

        json payload = {
            {"platform", "windows"},
            {"osName", "Windows"},
            {"brandSubtitle", brand_sub},
            {"hwLabel", hw_label},
            {"chip", hw_.gpu_name},
            {"vramGB", hw_.vram_gb},
            {"ramGB", hw_.ram_gb},
            {"isAmd", hw_.is_amd},
            {"modelsDir", models_dir_.u8string()},
            {"workspaceDir", workspace_dir_.u8string()},
            {"defaultWorkspaceDir", default_workspace_dir_.u8string()},
            {"activeManifest", active_manifest_path_},
            {"activeModelName", active_model_name_},
            {"activePort", active_port_},
            {"engineReady", engine_ready_},
            {"engineBooting", is_engine_running() && !engine_ready_},
            {"downloading", is_download_running()},
            {"autoLaunch", auto_launch_last_},
            {"agenticMode", agentic_mode_},
            {"enableTools", enable_tools_},
            {"allowFileWrite", allow_file_write_},
            {"allowHostExec", allow_host_exec_},
            {"headlessBrowsing", headless_browsing_},
            {"pendingRestart", pending_restart},
            {"securitySummary", security_summary_label()},
            {"models", models_arr}
        };
        return payload.dump();
    }

    void push_hub_state_to_js() {
        update_tray_tooltip();
        refresh_topbar();
        if (!webview_ready_ || !webview_ || !showing_hub_) return;
        std::string js = "window.onMoecherState && window.onMoecherState(" + build_hub_state_json() + ");";
        webview_->ExecuteScript(utf8_to_wide(js).c_str(), nullptr);
    }

    void append_console_line_to_js(const std::string& line) {
        if (!webview_ready_ || !webview_ || !showing_hub_ || line.empty()) return;
        json arr = json::array({line});
        std::string js = "window.onMoecherLog && window.onMoecherLog((" + arr.dump() + ")[0]);";
        webview_->ExecuteScript(utf8_to_wide(js).c_str(), nullptr);
    }

    void show_hub_in_webview() {
        rescan_models();
        showing_hub_ = true;
        refresh_topbar();
        if (!webview_ready_ || !webview_) return;
        std::string html = moecher::launcher::build_launcher_hub_html(build_hub_state_json());
        webview_->NavigateToString(utf8_to_wide(html).c_str());
    }

    void load_active_workbench_in_webview() {
        if (!engine_ready_ || !webview_ready_ || !webview_) return;
        showing_hub_ = false;
        refresh_topbar();
        std::wstring url = L"http://127.0.0.1:" + std::to_wstring(active_port_) + L"/";
        webview_->Navigate(url.c_str());
    }

    // --------------------------------------------------------------------------
    //  Security Confirmation Dialogs (matching MoecherMacApp.mm)
    // --------------------------------------------------------------------------
    bool confirm_file_write_permission() {
        std::wstring msg =
            L"This allows the model to create, edit, and overwrite files inside your selected Workspace Sandbox folder:\n\n" +
            workspace_dir_.wstring() +
            L"\n\nRisks:\n"
            L"\u2022 Model mistakes or prompt injection from untrusted documents/web pages can modify or overwrite files inside this workspace folder.\n\n"
            L"Recommendation: Point the workspace only at an isolated scratch directory or a Git-tracked project with clean commits.\n\n"
            L"Allow Workspace File Writes?";
        return MessageBoxW(
            hwnd_, msg.c_str(),
            L"Enable AI File Creation & Editing in Workspace?",
            MB_ICONWARNING | MB_OKCANCEL | MB_DEFBUTTON2) == IDOK;
    }

    bool confirm_host_exec_permission(bool is_headless) {
        const wchar_t* title = is_headless
            ? L"SECURITY WARNING: Enable Headless Browser & Host Execution?"
            : L"SECURITY WARNING: Enable Host OS Shell & Local MCP Execution?";
        const wchar_t* body =
            L"Enabling this option allows commands generated by the AI model (and local stdio MCP server processes) to execute directly on Windows under your user account!\n\n"
            L"Understand the risks before proceeding:\n"
            L"\u2022 Indirect prompt injection from untrusted files, repos, or web pages can trick the model into running arbitrary shell commands.\n"
            L"\u2022 Shell commands are NOT confined to the workspace folder \u2014 they run with your Windows user permissions.\n"
            L"\u2022 Never expose a host-exec server port to untrusted networks (the launcher binds strictly to 127.0.0.1 loopback).\n\n"
            L"For your safety, Host Execution automatically resets to OFF whenever you quit Minnie.\n\n"
            L"Click OK only if you accept these risks.";
        return MessageBoxW(
            hwnd_, body, title,
            MB_ICONERROR | MB_OKCANCEL | MB_DEFBUTTON2) == IDOK;
    }

    // --------------------------------------------------------------------------
    //  JS Message Handler
    // --------------------------------------------------------------------------
    void on_js_message(const std::string& raw_json) {
        json body = json::parse(raw_json, nullptr, false);
        if (!body.is_object()) return;
        std::string action = body.value("action", "");

        if (action == "launch") {
            std::string mf = body.value("manifest", "");
            std::string nm = body.value("name", "");
            if (nm.empty()) nm = display_name_for_manifest(mf);
            if (!mf.empty()) start_engine_with_manifest(mf, nm);
        } else if (action == "restartActive") {
            if (!active_manifest_path_.empty()) {
                start_engine_with_manifest(active_manifest_path_, active_model_name_);
            }
        } else if (action == "setPerm") {
            std::string field = body.value("field", "");
            bool val = body.value("value", false);
            if (field == "enableTools") {
                enable_tools_ = val;
                if (!val) {
                    agentic_mode_ = false;
                    allow_file_write_ = false;
                    allow_host_exec_ = false;
                    headless_browsing_ = false;
                }
            } else if (field == "agenticMode") {
                agentic_mode_ = val;
                if (val) enable_tools_ = true;
            } else if (field == "allowFileWrite") {
                if (val) {
                    if (confirm_file_write_permission()) {
                        allow_file_write_ = true;
                        enable_tools_ = true;
                    }
                } else {
                    allow_file_write_ = false;
                }
            } else if (field == "allowHostExec") {
                if (val) {
                    if (confirm_host_exec_permission(false)) {
                        allow_host_exec_ = true;
                        enable_tools_ = true;
                    }
                } else {
                    allow_host_exec_ = false;
                    headless_browsing_ = false;
                }
            } else if (field == "headlessBrowsing") {
                if (val) {
                    if (allow_host_exec_ || confirm_host_exec_permission(true)) {
                        headless_browsing_ = true;
                        allow_host_exec_ = true;
                        enable_tools_ = true;
                    }
                } else {
                    headless_browsing_ = false;
                }
            }
            save_state();
            push_hub_state_to_js();
        } else if (action == "resetSafeMode") {
            agentic_mode_ = false;
            enable_tools_ = false;
            allow_file_write_ = false;
            allow_host_exec_ = false;
            headless_browsing_ = false;
            save_state();
            push_hub_state_to_js();
        } else if (action == "chooseWorkspace") {
            choose_workspace_folder();
        } else if (action == "resetWorkspace") {
            workspace_dir_ = default_workspace_dir_;
            save_state();
            push_hub_state_to_js();
        } else if (action == "openWorkspaceDir") {
            open_workspace_folder();
        } else if (action == "openChat") {
            load_active_workbench_in_webview();
        } else if (action == "openBrowser") {
            open_in_browser();
        } else if (action == "stopServer") {
            stop_engine_task();
            push_hub_state_to_js();
        } else if (action == "rescan") {
            rescan_models();
            push_hub_state_to_js();
        } else if (action == "addFolder") {
            choose_model_folder();
        } else if (action == "openModelsDir") {
            open_models_folder();
        } else if (action == "reveal") {
            std::string p = body.value("path", "");
            if (!p.empty()) {
                std::wstring arg = L"/select,\"" + fs::u8path(p).make_preferred().wstring() + L"\"";
                ShellExecuteW(nullptr, L"open", L"explorer.exe", arg.c_str(), nullptr, SW_SHOWNORMAL);
            }
        } else if (action == "setAutoLaunch") {
            auto_launch_last_ = body.value("value", false);
            save_state();
        } else if (action == "download") {
            std::string key = body.value("key", "");
            if (!key.empty()) start_download_for_model_key(key);
        } else if (action == "cancelTask") {
            if (is_download_running()) {
                stop_download_task();
                append_console_line_to_js("\n[Cancelled model download]\n");
            } else if (is_engine_running() && !engine_ready_) {
                stop_engine_task();
                append_console_line_to_js("\n[Stopped model startup]\n");
            }
            push_hub_state_to_js();
        }
    }

    // --------------------------------------------------------------------------
    //  Engine Spawning, Output Streaming & WinHTTP Health Polling
    // --------------------------------------------------------------------------
    fs::path find_bundled_engine_exe() const {
        std::error_code ec;
        if (hw_.is_amd) {
            for (const fs::path& cand : {
                exe_dir_ / "moecher-amd.exe",
                exe_dir_ / "moecher.exe",
                exe_dir_.parent_path() / "build_amd" / "moecher.exe",
                exe_dir_.parent_path() / "moecher-amd.exe"
            }) {
                if (fs::is_regular_file(cand, ec)) return cand;
            }
        }
        for (const fs::path& cand : {
            exe_dir_ / "moecher.exe",
            exe_dir_.parent_path() / "build" / "moecher.exe",
            exe_dir_.parent_path() / "moecher.exe"
        }) {
            if (fs::is_regular_file(cand, ec)) return cand;
        }
        return exe_dir_ / "moecher.exe";
    }

    void start_engine_with_manifest(const std::string& manifest_utf8, const std::string& display_name) {
        stop_engine_task();

        fs::path engine_exe = find_bundled_engine_exe();
        std::error_code ec;
        if (!fs::is_regular_file(engine_exe, ec)) {
            if (!showing_hub_) show_hub_in_webview();
            append_console_line_to_js("[ERROR] Engine binary not found at " + engine_exe.u8string() + "\n");
            return;
        }

        fs::path ws_dir = workspace_dir_.empty() ? default_workspace_dir_ : workspace_dir_;
        fs::create_directories(ws_dir, ec);

        active_port_ = pick_available_port(active_port_ > 0 ? active_port_ : 8001);
        fs::path canon_mf = fs::weakly_canonical(fs::u8path(manifest_utf8), ec);
        active_manifest_path_ = (ec ? fs::u8path(manifest_utf8).lexically_normal() : canon_mf).u8string();
        active_model_name_ = display_name.empty() ? "Model" : display_name;
        engine_ready_ = false;
        launched_config_sig_ = current_config_signature();
        save_state();

        std::vector<std::wstring> args = {
            engine_exe.wstring(),
            L"-m", fs::u8path(active_manifest_path_).wstring(),
            L"--host", L"127.0.0.1",
            L"--port", std::to_wstring(active_port_),
            L"--proxy-port", std::to_wstring(active_port_ + 1),
            L"--workspace", ws_dir.wstring(),
            L"--log", log_file_path_.wstring(),
            L"--mode", agentic_mode_ ? L"agentic" : L"chat"
        };
        if (enable_tools_ || agentic_mode_ || allow_file_write_ || allow_host_exec_ || headless_browsing_) {
            args.push_back(L"--tools");
        } else {
            args.push_back(L"--no-tools");
        }
        if (allow_file_write_)   args.push_back(L"--allow-file-write");
        if (allow_host_exec_)    args.push_back(L"--allow-host-exec");
        if (headless_browsing_) args.push_back(L"--headless-browsing");

        std::wstring cmdline;
        for (size_t i = 0; i < args.size(); ++i) {
            if (i > 0) cmdline.push_back(L' ');
            cmdline += quote_cmd_arg(args[i]);
        }

        std::wstring wtitle = L"Minnie \u2014 Loading " + utf8_to_wide(active_model_name_) + L" on Moecher...";
        SetWindowTextW(hwnd_, wtitle.c_str());
        if (!showing_hub_) show_hub_in_webview();
        if (webview_ready_ && webview_) {
            webview_->ExecuteScript(L"if(document.getElementById('consolePre'))document.getElementById('consolePre').textContent='';", nullptr);
        }
        append_console_line_to_js(
            ">>> Launching " + active_model_name_ +
            "\n>>> Engine:    " + engine_exe.u8string() +
            "\n>>> Security:  " + security_summary_label() +
            "\n>>> Workspace: " + ws_dir.u8string() +
            "\n>>> Local API: http://127.0.0.1:" + std::to_string(active_port_) + "\n\n");

        _wputenv_s(L"MOECHER_MODELS_DIR", models_dir_.wstring().c_str());

        SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
        HANDLE rd_pipe = nullptr, wr_pipe = nullptr;
        if (!CreatePipe(&rd_pipe, &wr_pipe, &sa, 0)) {
            append_console_line_to_js("[ERROR] CreatePipe failed.\n");
            return;
        }
        SetHandleInformation(rd_pipe, HANDLE_FLAG_INHERIT, 0);

        STARTUPINFOW si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
        si.wShowWindow = SW_HIDE;
        si.hStdOutput = wr_pipe;
        si.hStdError  = wr_pipe;
        si.hStdInput  = GetStdHandle(STD_INPUT_HANDLE);

        PROCESS_INFORMATION pi{};
        std::vector<wchar_t> mutable_cmd(cmdline.begin(), cmdline.end());
        mutable_cmd.push_back(L'\0');

        BOOL ok = CreateProcessW(
            engine_exe.wstring().c_str(),
            mutable_cmd.data(),
            nullptr, nullptr, TRUE,
            CREATE_NO_WINDOW,
            nullptr,
            runtime_cwd_dir_.wstring().c_str(),
            &si, &pi);
        CloseHandle(wr_pipe);

        if (!ok) {
            CloseHandle(rd_pipe);
            append_console_line_to_js("[ERROR] Failed to spawn moecher.exe (Win32 error " + std::to_string(GetLastError()) + ")\n");
            return;
        }

        if (job_handle_) AssignProcessToJobObject(job_handle_, pi.hProcess);
        CloseHandle(pi.hThread);
        engine_proc_ = pi.hProcess;
        const uint64_t my_gen = ++engine_gen_;

        HANDLE wait_proc = nullptr;
        DuplicateHandle(GetCurrentProcess(), pi.hProcess, GetCurrentProcess(), &wait_proc, 0, FALSE, DUPLICATE_SAME_ACCESS);

        push_hub_state_to_js();

        // Reader + Exit watcher thread
        HWND target_hwnd = hwnd_;
        std::thread([target_hwnd, rd_pipe, wait_proc, my_gen]() {
            char buf[4096];
            DWORD n = 0;
            while (ReadFile(rd_pipe, buf, sizeof(buf), &n, nullptr) && n > 0) {
                auto* chunk = new std::string(buf, n);
                if (!PostMessageW(target_hwnd, WM_APP_CONSOLE_LOG, (WPARAM)my_gen, reinterpret_cast<LPARAM>(chunk))) {
                    delete chunk;
                    break;
                }
            }
            CloseHandle(rd_pipe);
            DWORD exit_code = 0;
            if (wait_proc) {
                WaitForSingleObject(wait_proc, INFINITE);
                GetExitCodeProcess(wait_proc, &exit_code);
                CloseHandle(wait_proc);
            }
            PostMessageW(target_hwnd, WM_APP_ENGINE_EXITED, (WPARAM)my_gen, (LPARAM)exit_code);
        }).detach();

        // Health poll thread (/v1/models)
        int poll_port = active_port_;
        std::thread([this, target_hwnd, my_gen, poll_port]() {
            while (engine_gen_.load() == my_gen && !is_quitting_) {
                Sleep(300);
                if (engine_gen_.load() != my_gen) break;
                if (check_local_http_200(poll_port, L"/v1/models")) {
                    PostMessageW(target_hwnd, WM_APP_ENGINE_READY, (WPARAM)my_gen, 0);
                    break;
                }
            }
        }).detach();
    }

    static bool check_local_http_200(int port, const wchar_t* path) {
        HINTERNET ses = WinHttpOpen(L"MoecherLauncher/2.10", WINHTTP_ACCESS_TYPE_NO_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
        if (!ses) return false;
        WinHttpSetTimeouts(ses, 600, 600, 800, 800);
        HINTERNET con = WinHttpConnect(ses, L"127.0.0.1", (INTERNET_PORT)port, 0);
        bool ok = false;
        if (con) {
            HINTERNET req = WinHttpOpenRequest(con, L"GET", path, nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, 0);
            if (req) {
                if (WinHttpSendRequest(req, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
                    WinHttpReceiveResponse(req, nullptr)) {
                    DWORD status = 0, sz = sizeof(status);
                    if (WinHttpQueryHeaders(req, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                            WINHTTP_HEADER_NAME_BY_INDEX, &status, &sz, WINHTTP_NO_HEADER_INDEX)) {
                        ok = (status == 200);
                    }
                }
                WinHttpCloseHandle(req);
            }
            WinHttpCloseHandle(con);
        }
        WinHttpCloseHandle(ses);
        return ok;
    }

    void stop_engine_task() {
        ++engine_gen_;
        if (engine_proc_) {
            DWORD code = 0;
            if (GetExitCodeProcess(engine_proc_, &code) && code == STILL_ACTIVE) {
                TerminateProcess(engine_proc_, 0);
                WaitForSingleObject(engine_proc_, 2500);
            }
            CloseHandle(engine_proc_);
            engine_proc_ = nullptr;
        }
        engine_ready_ = false;
        launched_config_sig_.clear();
        if (hwnd_ && !is_quitting_) {
            SetWindowTextW(hwnd_, L"Minnie \u2014 Moecher Model Hub");
        }
        update_tray_tooltip();
        rebuild_quick_switch_menu();
    }

    // --------------------------------------------------------------------------
    //  1-Click Hugging Face Model Downloader (Zero-Python PowerShell + Python support)
    // --------------------------------------------------------------------------
    fs::path find_downloader_ps1() const {
        std::error_code ec;
        for (const fs::path& cand : {
            exe_dir_ / "download_model.ps1",
            exe_dir_ / "installer" / "download_model.ps1",
            exe_dir_.parent_path() / "installer" / "download_model.ps1"
        }) {
            if (fs::is_regular_file(cand, ec)) return cand;
        }
        return {};
    }

    void start_download_for_model_key(const std::string& model_key) {
        if (is_download_running()) return;

        fs::path ps1 = find_downloader_ps1();
        if (ps1.empty()) {
            append_console_line_to_js("[ERROR] Bundled download_model.ps1 not found near executable.\n");
            return;
        }

        if (webview_ready_ && webview_) {
            webview_->ExecuteScript(L"if(document.getElementById('consolePre'))document.getElementById('consolePre').textContent='';", nullptr);
        }
        append_console_line_to_js(">>> Downloading '" + model_key + "' from Hugging Face into " + models_dir_.u8string() + "...\n");

        std::vector<std::wstring> args = {
            L"powershell.exe",
            L"-NoProfile",
            L"-ExecutionPolicy", L"Bypass",
            L"-File", ps1.wstring(),
            L"-Model", utf8_to_wide(model_key),
            L"-DestDir", models_dir_.wstring()
        };
        std::wstring cmdline;
        for (size_t i = 0; i < args.size(); ++i) {
            if (i > 0) cmdline.push_back(L' ');
            cmdline += quote_cmd_arg(args[i]);
        }

        SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
        HANDLE rd_pipe = nullptr, wr_pipe = nullptr;
        if (!CreatePipe(&rd_pipe, &wr_pipe, &sa, 0)) return;
        SetHandleInformation(rd_pipe, HANDLE_FLAG_INHERIT, 0);

        STARTUPINFOW si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
        si.wShowWindow = SW_HIDE;
        si.hStdOutput = wr_pipe;
        si.hStdError  = wr_pipe;
        si.hStdInput  = GetStdHandle(STD_INPUT_HANDLE);

        PROCESS_INFORMATION pi{};
        std::vector<wchar_t> mutable_cmd(cmdline.begin(), cmdline.end());
        mutable_cmd.push_back(L'\0');

        BOOL ok = CreateProcessW(
            nullptr,
            mutable_cmd.data(),
            nullptr, nullptr, TRUE,
            CREATE_NO_WINDOW,
            nullptr,
            app_support_dir_.wstring().c_str(),
            &si, &pi);
        CloseHandle(wr_pipe);

        if (!ok) {
            CloseHandle(rd_pipe);
            append_console_line_to_js("[ERROR] Could not start PowerShell downloader.\n");
            return;
        }

        if (job_handle_) AssignProcessToJobObject(job_handle_, pi.hProcess);
        CloseHandle(pi.hThread);
        download_proc_ = pi.hProcess;
        const uint64_t dl_gen = ++download_gen_;

        HANDLE wait_proc = nullptr;
        DuplicateHandle(GetCurrentProcess(), pi.hProcess, GetCurrentProcess(), &wait_proc, 0, FALSE, DUPLICATE_SAME_ACCESS);

        push_hub_state_to_js();

        HWND target_hwnd = hwnd_;
        std::thread([target_hwnd, rd_pipe, wait_proc, dl_gen]() {
            char buf[4096];
            DWORD n = 0;
            while (ReadFile(rd_pipe, buf, sizeof(buf), &n, nullptr) && n > 0) {
                std::string s(buf, n);
                for (char& c : s) {
                    if (c == '\r') c = '\n';
                }
                auto* chunk = new std::string(std::move(s));
                if (!PostMessageW(target_hwnd, WM_APP_CONSOLE_LOG, 0, reinterpret_cast<LPARAM>(chunk))) {
                    delete chunk;
                    break;
                }
            }
            CloseHandle(rd_pipe);
            DWORD exit_code = 0;
            if (wait_proc) {
                WaitForSingleObject(wait_proc, INFINITE);
                GetExitCodeProcess(wait_proc, &exit_code);
                CloseHandle(wait_proc);
            }
            PostMessageW(target_hwnd, WM_APP_DOWNLOAD_DONE, (WPARAM)dl_gen, (LPARAM)exit_code);
        }).detach();
    }

    void stop_download_task() {
        ++download_gen_;
        if (download_proc_) {
            DWORD code = 0;
            if (GetExitCodeProcess(download_proc_, &code) && code == STILL_ACTIVE) {
                TerminateProcess(download_proc_, 1);
                WaitForSingleObject(download_proc_, 1500);
            }
            CloseHandle(download_proc_);
            download_proc_ = nullptr;
        }
    }

    // --------------------------------------------------------------------------
    //  Native Folder / File Pickers & Menu Actions
    // --------------------------------------------------------------------------
    bool pick_folder_dialog(const wchar_t* title, const fs::path& initial_dir, fs::path& out_path) {
        IFileOpenDialog* dlg = nullptr;
        HRESULT hr = CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dlg));
        if (FAILED(hr) || !dlg) return false;

        DWORD opts = 0;
        dlg->GetOptions(&opts);
        dlg->SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
        dlg->SetTitle(title);

        std::error_code ec;
        if (!initial_dir.empty() && fs::is_directory(initial_dir, ec)) {
            IShellItem* folder_item = nullptr;
            if (SUCCEEDED(SHCreateItemFromParsingName(initial_dir.wstring().c_str(), nullptr, IID_PPV_ARGS(&folder_item))) && folder_item) {
                dlg->SetFolder(folder_item);
                folder_item->Release();
            }
        }

        bool chosen = false;
        if (SUCCEEDED(dlg->Show(hwnd_))) {
            IShellItem* res = nullptr;
            if (SUCCEEDED(dlg->GetResult(&res)) && res) {
                PWSTR psz = nullptr;
                if (SUCCEEDED(res->GetDisplayName(SIGDN_FILESYSPATH, &psz)) && psz) {
                    out_path = fs::path(psz);
                    chosen = true;
                    CoTaskMemFree(psz);
                }
                res->Release();
            }
        }
        dlg->Release();
        return chosen;
    }

    void show_and_focus_window() {
        ShowWindow(hwnd_, SW_SHOW);
        if (IsIconic(hwnd_)) ShowWindow(hwnd_, SW_RESTORE);
        SetForegroundWindow(hwnd_);
    }

    void choose_workspace_folder() {
        show_and_focus_window();
        fs::path chosen;
        if (pick_folder_dialog(L"Choose Agentic Workspace Sandbox Directory", workspace_dir_, chosen)) {
            workspace_dir_ = chosen;
            save_state();
            push_hub_state_to_js();
        }
    }

    void choose_model_folder() {
        show_and_focus_window();
        fs::path chosen;
        if (!pick_folder_dialog(L"Select a Model Folder (containing moecher_manifest.json)", models_dir_, chosen)) {
            return;
        }
        std::string u8 = chosen.u8string();
        if (std::find(extra_model_dirs_.begin(), extra_model_dirs_.end(), u8) == extra_model_dirs_.end()) {
            extra_model_dirs_.push_back(u8);
            save_state();
        }
        rescan_models();
        fs::path direct_mf = chosen / "moecher_manifest.json";
        DiscoveredModelInfo info;
        if (inspect_manifest(direct_mf, info)) {
            start_engine_with_manifest(info.manifest, info.name);
        } else {
            show_hub_in_webview();
        }
    }

    void open_workspace_folder() {
        std::error_code ec;
        fs::path ws = workspace_dir_.empty() ? default_workspace_dir_ : workspace_dir_;
        fs::create_directories(ws, ec);
        ShellExecuteW(nullptr, L"open", ws.wstring().c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    }

    void open_models_folder() {
        std::error_code ec;
        fs::create_directories(models_dir_, ec);
        ShellExecuteW(nullptr, L"open", models_dir_.wstring().c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    }

    void open_log_file() {
        std::error_code ec;
        if (!fs::exists(log_file_path_, ec)) {
            std::ofstream f(log_file_path_);
        }
        ShellExecuteW(nullptr, L"open", log_file_path_.wstring().c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    }

    void open_in_browser() {
        if (!engine_ready_) {
            show_and_focus_window();
            show_hub_in_webview();
            return;
        }
        std::wstring url = L"http://127.0.0.1:" + std::to_wstring(active_port_) + L"/";
        ShellExecuteW(nullptr, L"open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    }

    void hide_window_to_tray() {
        ShowWindow(hwnd_, SW_HIDE);
        if (tray_added_ && !shown_tray_balloon_) {
            shown_tray_balloon_ = true;
            NOTIFYICONDATAW b = nid_;
            b.uFlags = NIF_INFO;
            wcscpy_s(b.szInfoTitle, L"Minnie");
            wcscpy_s(b.szInfo, engine_ready_
                ? L"Moecher local AI server is still running in the system tray. Click Minnie's tray icon anytime to reopen."
                : L"Minnie is minimized to the system tray.");
            b.dwInfoFlags = NIIF_INFO;
            Shell_NotifyIconW(NIM_MODIFY, &b);
        }
    }

    void quit_application() {
        is_quitting_ = true;
        stop_download_task();
        stop_engine_task();
        remove_tray_icon();
        DestroyWindow(hwnd_);
    }

    // --------------------------------------------------------------------------
    //  Win32 Window Procedure
    // --------------------------------------------------------------------------
    static LRESULT CALLBACK StaticWndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        MoecherWinLauncher* self = nullptr;
        if (msg == WM_NCCREATE) {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
            self = static_cast<MoecherWinLauncher*>(cs->lpCreateParams);
            self->hwnd_ = hwnd;
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        } else {
            self = reinterpret_cast<MoecherWinLauncher*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        }
        return self ? self->wnd_proc(hwnd, msg, wp, lp) : DefWindowProcW(hwnd, msg, wp, lp);
    }

    LRESULT wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        switch (msg) {
            case WM_ERASEBKGND:
                return 1;

            case WM_PAINT:
                paint_top_bar();
                return 0;

            case WM_SIZE:
                close_popup_menu();
                resize_webview();
                refresh_topbar();
                return 0;

            case WM_DPICHANGED: {
                close_popup_menu();
                auto* nr = reinterpret_cast<RECT*>(lp);
                if (nr) {
                    SetWindowPos(hwnd, nullptr, nr->left, nr->top, nr->right - nr->left, nr->bottom - nr->top, SWP_NOZORDER | SWP_NOACTIVATE);
                }
                resize_webview();
                refresh_topbar();
                return 0;
            }

            case WM_MOUSEMOVE: {
                if (!tracking_mouse_) {
                    TRACKMOUSEEVENT tme{sizeof(tme), TME_LEAVE, hwnd, 0};
                    TrackMouseEvent(&tme);
                    tracking_mouse_ = true;
                }
                POINT pt{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
                int hit = (pt.y < topbar_height_px()) ? hit_test_topbar_pill(pt) : -1;
                if (hit != hovered_pill_id_) {
                    hovered_pill_id_ = hit;
                    refresh_topbar();
                    if (popup_hwnd_ && open_menu_id_ >= 0 && open_menu_id_ <= 3 && hit >= 0 && hit <= 3 && hit != open_menu_id_) {
                        trigger_topbar_menu(hit);
                    }
                }
                SetCursor(LoadCursorW(nullptr, hit >= 0 ? IDC_HAND : IDC_ARROW));
                return 0;
            }

            case WM_MOUSELEAVE:
                tracking_mouse_ = false;
                if (hovered_pill_id_ != -1) {
                    hovered_pill_id_ = -1;
                    refresh_topbar();
                }
                return 0;

            case WM_LBUTTONDOWN: {
                POINT pt{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
                if (pt.y < topbar_height_px()) {
                    int hit = hit_test_topbar_pill(pt);
                    if (hit >= 0 && hit <= 3) {
                        bool just_closed_same = (closed_menu_id_ == hit) && ((GetTickCount64() - last_popup_close_tick_) < 180);
                        if (open_menu_id_ == hit || just_closed_same) {
                            close_popup_menu();
                            closed_menu_id_ = -1;
                        } else {
                            trigger_topbar_menu(hit);
                        }
                    } else if (hit == 10) {
                        close_popup_menu();
                        show_hub_in_webview();
                    } else if (hit == 11) {
                        close_popup_menu();
                        if (engine_ready_) load_active_workbench_in_webview();
                        else show_hub_in_webview();
                    } else if (hit == 12) {
                        close_popup_menu();
                        if (engine_ready_ && showing_hub_) load_active_workbench_in_webview();
                        else show_hub_in_webview();
                    } else {
                        close_popup_menu();
                    }
                    return 0;
                }
                break;
            }

            case WM_GETMINMAXINFO: {
                auto* mmi = reinterpret_cast<MINMAXINFO*>(lp);
                mmi->ptMinTrackSize.x = 920;
                mmi->ptMinTrackSize.y = 660;
                return 0;
            }

            case WM_CLOSE:
                if (!is_quitting_) {
                    hide_window_to_tray();
                    return 0;
                }
                break;

            case WM_DESTROY:
                PostQuitMessage(0);
                return 0;

            case WM_APP_ACTIVATE:
                show_and_focus_window();
                return 0;

            case WM_APP_TRAYICON:
                if (lp == WM_LBUTTONUP || lp == WM_LBUTTONDBLCLK) {
                    show_and_focus_window();
                } else if (lp == WM_RBUTTONUP || lp == WM_CONTEXTMENU) {
                    show_tray_context_menu();
                }
                return 0;

            case WM_APP_CONSOLE_LOG: {
                auto* chunk = reinterpret_cast<std::string*>(lp);
                if (chunk) {
                    if (wp == 0 || (uint64_t)wp == engine_gen_.load()) {
                        append_console_line_to_js(*chunk);
                    }
                    delete chunk;
                }
                return 0;
            }

            case WM_APP_ENGINE_READY: {
                if ((uint64_t)wp != engine_gen_.load() || engine_ready_) return 0;
                engine_ready_ = true;
                std::wstring mode_tag;
                if (allow_host_exec_ || headless_browsing_) mode_tag = L" [HOST EXEC]";
                else if (allow_file_write_) mode_tag = L" [Agentic/Write]";
                else if (enable_tools_ || agentic_mode_) mode_tag = L" [Tools]";
                std::wstring title = L"Minnie \u2014 " + utf8_to_wide(active_model_name_) +
                                     mode_tag + L" (Moecher http://127.0.0.1:" + std::to_wstring(active_port_) + L")";
                SetWindowTextW(hwnd_, title.c_str());
                update_tray_tooltip();
                rebuild_quick_switch_menu();
                load_active_workbench_in_webview();
                return 0;
            }

            case WM_APP_ENGINE_EXITED: {
                if ((uint64_t)wp != engine_gen_.load() || is_quitting_) return 0;
                if (engine_proc_) {
                    CloseHandle(engine_proc_);
                    engine_proc_ = nullptr;
                }
                engine_ready_ = false;
                SetWindowTextW(hwnd_, L"Minnie \u2014 Moecher Model Hub");
                update_tray_tooltip();
                rebuild_quick_switch_menu();
                if (!showing_hub_) show_hub_in_webview();
                append_console_line_to_js("\n[Engine exited with status " + std::to_string((int)lp) + "]\n");
                push_hub_state_to_js();
                return 0;
            }

            case WM_APP_DOWNLOAD_DONE: {
                if ((uint64_t)wp != download_gen_.load()) return 0;
                if (download_proc_) {
                    CloseHandle(download_proc_);
                    download_proc_ = nullptr;
                }
                rescan_models();
                if ((DWORD)lp == 0) {
                    append_console_line_to_js("\n[SUCCESS] Download complete! Ready to launch above.\n");
                } else {
                    append_console_line_to_js("\n[Download exited with code " + std::to_string((int)lp) + "]\n");
                }
                push_hub_state_to_js();
                return 0;
            }

            case WM_COMMAND: {
                UINT id = LOWORD(wp);
                if (id >= IDM_QUICK_SWITCH_BASE && id <= IDM_QUICK_SWITCH_MAX) {
                    size_t idx = id - IDM_QUICK_SWITCH_BASE;
                    if (idx < discovered_models_.size()) {
                        show_and_focus_window();
                        start_engine_with_manifest(discovered_models_[idx].manifest, discovered_models_[idx].name);
                    }
                    return 0;
                }
                switch (id) {
                    case IDM_SHOW_WINDOW:      show_and_focus_window(); return 0;
                    case IDM_SHOW_HUB:         show_and_focus_window(); show_hub_in_webview(); return 0;
                    case IDM_SHOW_WORKBENCH:
                        show_and_focus_window();
                        if (engine_ready_) load_active_workbench_in_webview();
                        else show_hub_in_webview();
                        return 0;
                    case IDM_ADD_MODEL_FOLDER: choose_model_folder(); return 0;
                    case IDM_CHOOSE_WORKSPACE: choose_workspace_folder(); return 0;
                    case IDM_OPEN_IN_BROWSER:  open_in_browser(); return 0;
                    case IDM_RELOAD_VIEW:
                        if (showing_hub_) { rescan_models(); push_hub_state_to_js(); }
                        else if (webview_) webview_->Reload();
                        return 0;
                    case IDM_OPEN_WORKSPACE:   open_workspace_folder(); return 0;
                    case IDM_OPEN_MODELS:      open_models_folder(); return 0;
                    case IDM_VIEW_LOG:         open_log_file(); return 0;
                    case IDM_STOP_SERVER:      stop_engine_task(); show_hub_in_webview(); return 0;
                    case IDM_HIDE_TO_TRAY:     hide_window_to_tray(); return 0;
                    case IDM_WIN_MINIMIZE:     ShowWindow(hwnd_, SW_MINIMIZE); return 0;
                    case IDM_WIN_MAX_RESTORE:  ShowWindow(hwnd_, IsZoomed(hwnd_) ? SW_RESTORE : SW_MAXIMIZE); return 0;
                    case IDM_ABOUT:
                        MessageBoxW(
                            hwnd_,
                            L"MinnieTheMoEcher Project\n\n"
                            L"\u2022 Minnie (Minnie.exe / Minnie.app / Web UI): Desktop User Interface & Interactive Workbench\n"
                            L"\u2022 Moecher (moecher.exe / moecher): Bare-Metal Local AI Server, Inference Engine & Agentic Runtime\n\n"
                            L"Closing the Minnie window keeps your local Moecher OpenAI-compatible server running in the System Tray.",
                            L"About Minnie — MinnieTheMoEcher",
                            MB_ICONINFORMATION | MB_OK);
                        return 0;
                    case IDM_QUIT_APP:         quit_application(); return 0;
                }
                break;
            }
        }
        return DefWindowProcW(hwnd, msg, wp, lp);
    }
};

int WINAPI wWinMain(HINSTANCE hInstance, HINSTANCE, PWSTR lpCmdLine, int) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    // Support quick CLI smoke-check (`MinnieTheMoEcher.exe --self-check`) for CI & build verification
    if (lpCmdLine && wcsstr(lpCmdLine, L"--self-check") != nullptr) {
        HardwareInfo hw = detect_windows_hardware();
        std::string html = moecher::launcher::build_launcher_hub_html("{}");
        return (html.size() > 4000 && !hw.gpu_name.empty()) ? 0 : 1;
    }

    HANDLE single_mutex = CreateMutexW(nullptr, TRUE, kMutexName);
    if (single_mutex && GetLastError() == ERROR_ALREADY_EXISTS) {
        HWND existing = FindWindowW(kWndClassName, nullptr);
        if (existing) {
            PostMessageW(existing, WM_APP_ACTIVATE, 0, 0);
        }
        CloseHandle(single_mutex);
        return 0;
    }

    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    enable_win32_dark_menus();

    Gdiplus::GdiplusStartupInput gdiplus_in{};
    ULONG_PTR gdiplus_token = 0;
    Gdiplus::GdiplusStartup(&gdiplus_token, &gdiplus_in, nullptr);

    int exit_code = 0;
    {
        MoecherWinLauncher app(hInstance);
        if (!app.init()) {
            exit_code = 1;
        } else {
            ACCEL accels[] = {
                {FVIRTKEY | FCONTROL, 'M', IDM_SHOW_HUB},
                {FVIRTKEY | FCONTROL, 'O', IDM_ADD_MODEL_FOLDER},
                {FVIRTKEY | FCONTROL, '1', IDM_SHOW_WORKBENCH},
                {FVIRTKEY | FCONTROL, '2', IDM_SHOW_HUB},
                {FVIRTKEY | FCONTROL, 'B', IDM_OPEN_IN_BROWSER},
                {FVIRTKEY | FCONTROL, 'L', IDM_VIEW_LOG},
                {FVIRTKEY | FCONTROL, 'W', IDM_HIDE_TO_TRAY},
                {FVIRTKEY | FCONTROL, 'Q', IDM_QUIT_APP},
                {FVIRTKEY, VK_F5, IDM_RELOAD_VIEW}
            };
            HACCEL haccel = CreateAcceleratorTableW(accels, (int)(sizeof(accels) / sizeof(accels[0])));

            MSG msg{};
            while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
                if (!TranslateAcceleratorW(app.hwnd_, haccel, &msg)) {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
            if (haccel) DestroyAcceleratorTable(haccel);
            exit_code = (int)msg.wParam;
        }
    }

    if (gdiplus_token) Gdiplus::GdiplusShutdown(gdiplus_token);
    CoUninitialize();
    WSACleanup();
    if (single_mutex) CloseHandle(single_mutex);
    return exit_code;
}

