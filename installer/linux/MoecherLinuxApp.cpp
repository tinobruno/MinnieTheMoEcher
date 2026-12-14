// ==============================================================================
//  MoecherLinuxApp.cpp — Native Linux (GTK 3 + WebKit2GTK) Desktop Launcher
// ==============================================================================
//  Mirrors installer/macos/MoecherMacApp.mm on Ubuntu 24.x / Debian / Fedora:
//    - Embedded Model Hub & 1-Click Hugging Face Downloader (live console log)
//    - CPU Brand, ISA ([AVX-512 VNNI] / [AVX-VNNI] / [AVX2+FMA]), RAM &
//      Physical-Core Topology Auto-Detection (e.g. 24 physical P+E cores on
//      Intel Core i9-13950HX, 16 physical cores on Ryzen 9 5950X)
//    - Context Window (--ctx), Thinking Budget (--budget) & Thread Controls
//    - Opt-In Agentic & Tooling Permissions with Explicit Risk Warning Modals
//      (Safe Mode default; --allow-host-exec & --headless-browsing ALWAYS reset
//      to OFF on every cold launch)
//    - Optional Ubuntu Ayatana AppIndicator3 Top-Bar Tray via runtime dlopen()
// ==============================================================================

#include <gtk/gtk.h>
#include <webkit2/webkit2.h>
#include <jsc/jsc.h>

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <cpuid.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sched.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {

static volatile sig_atomic_t g_child_engine_pid = 0;
static volatile sig_atomic_t g_child_dl_pid     = 0;

static void CleanupChildOnSignal(int sig) {
    if (g_child_engine_pid > 0) kill((pid_t)g_child_engine_pid, SIGTERM);
    if (g_child_dl_pid > 0)     kill((pid_t)g_child_dl_pid, SIGTERM);
    _exit(128 + sig);
}

static bool IsLocalPortFree(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    int yes = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    struct sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_port        = htons((uint16_t)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int rc = bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr));
    close(fd);
    return (rc == 0);
}

static int PickAvailablePort(int preferred) {
    if (IsLocalPortFree(preferred)) return preferred;
    for (int p = preferred + 2; p < preferred + 40; p += 2) {
        if (IsLocalPortFree(p)) return p;
    }
    return preferred;
}

// Non-blocking HTTP GET check against http://127.0.0.1:<port>/v1/models
static bool ProbeLocalHttp200(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;

    struct timeval tv{};
    tv.tv_sec  = 0;
    tv.tv_usec = 250000; // 250 ms
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    struct sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_port        = htons((uint16_t)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        close(fd);
        return false;
    }

    char req[128];
    int n = std::snprintf(req, sizeof(req),
                          "GET /v1/models HTTP/1.0\r\nHost: 127.0.0.1:%d\r\nConnection: close\r\n\r\n",
                          port);
    if (send(fd, req, (size_t)n, MSG_NOSIGNAL) <= 0) {
        close(fd);
        return false;
    }
    char resp[256] = {0};
    ssize_t r = recv(fd, resp, sizeof(resp) - 1, 0);
    close(fd);
    if (r <= 0) return false;
    resp[r] = '\0';
    return (std::strstr(resp, " 200 ") != nullptr);
}

static std::string DetectCpuIsaBadge() {
#if defined(__x86_64__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) >= 7) {
        __cpuid(1, eax, ebx, ecx, edx);
        const bool osxsave = (ecx & (1u << 27)) != 0;
        const bool fma     = (ecx & (1u << 12)) != 0;
        const bool f16c    = (ecx & (1u << 29)) != 0;
        if (osxsave && fma && f16c) {
            unsigned int xcr0_lo = 0, xcr0_hi = 0;
            __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
            if ((xcr0_lo & 0xE6u) == 0xE6u) {
                __cpuid_count(7, 0, eax, ebx, ecx, edx);
                if ((ebx & (1u << 16)) && (ebx & (1u << 30)) && (ebx & (1u << 31)) && (ecx & (1u << 11))) {
                    return "AVX-512 VNNI";
                }
            }
            if ((xcr0_lo & 0x06u) == 0x06u) {
                __cpuid_count(7, 0, eax, ebx, ecx, edx);
                if (eax >= 1u) {
                    __cpuid_count(7, 1, eax, ebx, ecx, edx);
                    if (eax & (1u << 4)) return "AVX-VNNI";
                }
                return "AVX2+FMA";
            }
        }
    }
#endif
    return "CPU";
}

static std::string DetectCpuBrand() {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("model name", 0) == 0) {
            auto colon = line.find(':');
            if (colon != std::string::npos) {
                std::string name = line.substr(colon + 1);
                auto first = name.find_first_not_of(" \t");
                if (first != std::string::npos) name = name.substr(first);
                return name + " [" + DetectCpuIsaBadge() + "]";
            }
        }
    }
    return "x86_64 Linux [" + DetectCpuIsaBadge() + "]";
}

static int DetectSystemMemoryGB() {
    std::ifstream f("/proc/meminfo");
    std::string key, unit;
    size_t val = 0;
    while (f >> key >> val) {
        std::getline(f, unit);
        if (key == "MemTotal:") {
            double gb = (double)val / (1024.0 * 1024.0);
            return std::max(4, (int)std::llround(gb));
        }
    }
    return 16;
}

// Discover first logical CPU ID of each physical core (skips HT/SMT siblings!)
static std::vector<int> DetectPhysicalCoreCpuIds() {
    std::set<std::string> seen_groups;
    std::vector<int> phys_cpus;
    for (int cpu = 0; cpu < 256; ++cpu) {
        std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list";
        std::ifstream f(p);
        if (!f.is_open()) {
            if (cpu == 0) break;
            continue;
        }
        std::string grp;
        std::getline(f, grp);
        while (!grp.empty() && (grp.back() == '\n' || grp.back() == '\r' || grp.back() == ' ')) grp.pop_back();
        if (grp.empty()) continue;
        if (seen_groups.insert(grp).second) {
            int primary = cpu;
            try {
                primary = std::stoi(grp);
            } catch (...) {}
            phys_cpus.push_back(primary);
        }
    }
    if (phys_cpus.empty()) {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        for (long i = 0; i < std::max(1L, n); ++i) phys_cpus.push_back((int)i);
    }
    std::sort(phys_cpus.begin(), phys_cpus.end());
    return phys_cpus;
}

struct LinuxIntelIgpuProbe {
    bool        detected     = false;
    bool        opencl_ready = false;
    std::string name         = "Intel UHD Graphics";
};

// Detect Intel integrated GPU (e.g. Intel Core i9-13950HX 32-EU Intel UHD Graphics at PCI 0000:00:02.0)
// and verify whether Ubuntu's Intel OpenCL Compute Runtime ICD (intel-opencl-icd + ocl-icd-libopencl1) is installed.
static LinuxIntelIgpuProbe DetectIntelIntegratedGpu() {
    LinuxIntelIgpuProbe out;
    std::error_code ec;

    for (int idx = 0; idx < 8; ++idx) {
        fs::path dev_dir = "/sys/class/drm/card" + std::to_string(idx) + "/device";
        std::ifstream vf(dev_dir / "vendor");
        if (!vf.is_open()) continue;
        std::string vendor;
        vf >> vendor;
        if (vendor != "0x8086" && vendor != "0x8086\n") continue;

        // Check PCI BDF symlink: Intel CPU-integrated GPUs live on root bus 00:02.x (vs discrete PCIe bridges)
        char link_buf[512] = {0};
        ssize_t ln = readlink(dev_dir.c_str(), link_buf, sizeof(link_buf) - 1);
        std::string link_str = (ln > 0) ? std::string(link_buf, (size_t)ln) : "";
        const bool is_root_igpu = link_str.empty() || (link_str.find("0000:00:02.") != std::string::npos);
        if (!is_root_igpu) continue;

        out.detected = true;
        out.name     = "Intel UHD Graphics";
        break;
    }

    if (void* clh = dlopen("libOpenCL.so.1", RTLD_LAZY | RTLD_LOCAL)) {
        dlclose(clh);
        if (fs::is_directory("/etc/OpenCL/vendors", ec)) {
            for (const auto& e : fs::directory_iterator("/etc/OpenCL/vendors", ec)) {
                std::string fn = e.path().filename().string();
                std::transform(fn.begin(), fn.end(), fn.begin(), [](unsigned char c) { return (char)std::tolower(c); });
                if (fn.find("intel") != std::string::npos || fn.find("igdrcl") != std::string::npos) {
                    out.opencl_ready = true;
                    break;
                }
            }
        }
    }
    return out;
}

// Optional Ayatana AppIndicator3 dynamic loader (Ubuntu 24.04 GNOME top-bar tray without hard compile dep)
struct DynamicAppIndicator {
    void* handle = nullptr;
    void* indicator = nullptr;
    using fn_new_t        = void* (*)(const char*, const char*, int);
    using fn_set_status_t = void  (*)(void*, int);
    using fn_set_menu_t   = void  (*)(void*, GtkMenu*);
    using fn_set_title_t  = void  (*)(void*, const char*);
    using fn_set_label_t  = void  (*)(void*, const char*, const char*);
    using fn_set_icon_t   = void  (*)(void*, const char*, const char*);

    fn_new_t        p_new        = nullptr;
    fn_set_status_t p_set_status = nullptr;
    fn_set_menu_t   p_set_menu   = nullptr;
    fn_set_title_t  p_set_title  = nullptr;
    fn_set_label_t  p_set_label  = nullptr;
    fn_set_icon_t   p_set_icon   = nullptr;

    bool init(const std::string& icon_path, GtkMenu* menu) {
        const char* libs[] = {"libayatana-appindicator3.so.1", "libappindicator3.so.1"};
        for (const char* lib : libs) {
            handle = dlopen(lib, RTLD_LAZY | RTLD_LOCAL);
            if (handle) break;
        }
        if (!handle) return false;
        p_new        = reinterpret_cast<fn_new_t>(dlsym(handle, "app_indicator_new"));
        p_set_status = reinterpret_cast<fn_set_status_t>(dlsym(handle, "app_indicator_set_status"));
        p_set_menu   = reinterpret_cast<fn_set_menu_t>(dlsym(handle, "app_indicator_set_menu"));
        p_set_title  = reinterpret_cast<fn_set_title_t>(dlsym(handle, "app_indicator_set_title"));
        p_set_label  = reinterpret_cast<fn_set_label_t>(dlsym(handle, "app_indicator_set_label"));
        p_set_icon   = reinterpret_cast<fn_set_icon_t>(dlsym(handle, "app_indicator_set_icon_full"));
        if (!p_new || !p_set_status || !p_set_menu) return false;

        const char* icon_name = (!icon_path.empty() && fs::exists(icon_path)) ? icon_path.c_str() : "applications-science";
        indicator = p_new("minnie-the-moecher", icon_name, 0 /* APPLICATION_STATUS */);
        if (!indicator) return false;
        if (p_set_title) p_set_title(indicator, "MinnieTheMoEcher");
        if (p_set_icon && !icon_path.empty() && fs::exists(icon_path)) {
            p_set_icon(indicator, icon_path.c_str(), "MinnieTheMoEcher");
        }
        p_set_status(indicator, 1 /* ACTIVE */);
        p_set_menu(indicator, menu);
        return true;
    }

    void set_label(const std::string& lbl) {
        if (indicator && p_set_label) p_set_label(indicator, lbl.c_str(), "");
    }
};

struct DiscoveredModelInfo {
    std::string manifest;
    std::string name;
    std::string architecture;
    std::string dtype;
    double      size_gb = 0.0;
    bool        vision  = false;
};

class MoecherLinuxLauncher {
public:
    GtkWidget*         window            = nullptr;
    WebKitWebView*     web_view          = nullptr;
    GtkWidget*         tray_menu         = nullptr;
    GtkWidget*         tray_status_item  = nullptr;
    GtkWidget*         tray_sec_item     = nullptr;
    GtkWidget*         quick_switch_menu = nullptr;
    DynamicAppIndicator tray;
    bool               has_tray          = false;

    fs::path exe_dir;
    fs::path data_dir;
    fs::path config_dir;
    fs::path models_dir;
    fs::path default_workspace_dir;
    fs::path workspace_dir;
    fs::path logs_dir;
    fs::path log_file_path;
    fs::path state_file_path;
    fs::path icon_file_path;

    std::string cpu_brand;
    int         ram_gb         = 16;
    int         logical_cpus   = 4;
    std::vector<int> physical_core_ids;

    std::string active_manifest;
    std::string active_model_name;
    int         active_port    = 8001;
    bool        engine_ready   = false;
    bool        showing_hub    = true;
    bool        auto_launch    = false;
    bool        is_quitting    = false;

    // CPU, Intel UHD iGPU & Runtime Tuning Options
    int         cpu_threads       = 0;     // 0 = Auto (all physical cores pinned)
    bool        pin_phys_cores    = true;  // Pin to physical P+E cores (skip HT/SMT siblings)
    int         ctx_size          = 16384; // --ctx
    int         think_budget      = 512;   // --budget (-1 = model default, 0 = off, 512/1024/2048/8192)
    bool        has_intel_igpu    = false;
    bool        igpu_opencl_ready = false;
    std::string igpu_name         = "Intel UHD Graphics";
    std::string igpu_mode         = "off"; // "off", "auto", "0.20", "0.35", "0.50", "1.00"

    // Agentic & Tooling Security Flags
    bool        agentic_mode      = false;
    bool        enable_tools      = false;
    bool        allow_file_write  = false;
    bool        allow_host_exec   = false; // ALWAYS resets OFF on cold launch
    bool        headless_browsing = false; // ALWAYS resets OFF on cold launch
    std::string launched_sig;

    std::vector<std::string>         extra_model_dirs;
    std::vector<DiscoveredModelInfo> discovered_models;

    pid_t        engine_pid        = 0;
    GIOChannel*  engine_io         = nullptr;
    guint        engine_io_tag     = 0;
    GIOChannel*  engine_err_io     = nullptr;
    guint        engine_err_io_tag = 0;
    guint        engine_watch      = 0;
    guint        health_timer      = 0;

    pid_t        dl_pid            = 0;
    GIOChannel*  dl_io             = nullptr;
    guint        dl_io_tag         = 0;
    GIOChannel*  dl_err_io         = nullptr;
    guint        dl_err_io_tag     = 0;
    guint        dl_watch          = 0;

    void init_paths_and_hardware() {
        char self_buf[4096] = {0};
        ssize_t n = readlink("/proc/self/exe", self_buf, sizeof(self_buf) - 1);
        if (n > 0) {
            self_buf[n] = '\0';
            exe_dir = fs::path(self_buf).parent_path();
        } else {
            exe_dir = fs::current_path();
        }

        cpu_brand         = DetectCpuBrand();
        ram_gb            = DetectSystemMemoryGB();
        logical_cpus      = std::max(1, (int)sysconf(_SC_NPROCESSORS_ONLN));
        physical_core_ids = DetectPhysicalCoreCpuIds();
        {
            const auto ig     = DetectIntelIntegratedGpu();
            has_intel_igpu    = ig.detected;
            igpu_opencl_ready = ig.opencl_ready;
            igpu_name         = ig.name;
            igpu_mode         = ig.detected ? "auto" : "off";
        }

        ctx_size     = (ram_gb >= 32) ? 16384 : 8192;
        think_budget = 512;

        const char* home_env = std::getenv("HOME");
        fs::path home = (home_env && home_env[0]) ? fs::path(home_env) : fs::current_path();
        const char* xdg_data = std::getenv("XDG_DATA_HOME");
        const char* xdg_cfg  = std::getenv("XDG_CONFIG_HOME");

        data_dir   = (xdg_data && xdg_data[0]) ? (fs::path(xdg_data) / "MinnieTheMoEcher")
                                               : (home / ".local" / "share" / "MinnieTheMoEcher");
        config_dir = (xdg_cfg && xdg_cfg[0])   ? (fs::path(xdg_cfg) / "MinnieTheMoEcher")
                                               : (home / ".config" / "MinnieTheMoEcher");

        models_dir            = data_dir / "models";
        default_workspace_dir = data_dir / "workspace";
        workspace_dir         = default_workspace_dir;
        logs_dir              = data_dir / "logs";
        log_file_path         = logs_dir / "moecher.log";
        state_file_path       = config_dir / "launcher_state.json";

        std::error_code ec;
        for (const auto& d : {data_dir, config_dir, models_dir, default_workspace_dir, logs_dir}) {
            fs::create_directories(d, ec);
        }

        // Locate icon
        for (const auto& cand : {
                 exe_dir / "moecher_logo.png",
                 exe_dir / ".." / "share" / "icons" / "hicolor" / "512x512" / "apps" / "minnie-the-moecher.png",
                 exe_dir / ".." / "graphics" / "moecher_logo.png",
                 fs::path("/usr/share/icons/hicolor/512x512/apps/minnie-the-moecher.png")}) {
            if (fs::exists(cand, ec)) {
                icon_file_path = fs::canonical(cand, ec);
                break;
            }
        }

        load_state();
    }

    void load_state() {
        std::ifstream ifs(state_file_path);
        if (!ifs.is_open()) return;
        try {
            json st;
            ifs >> st;
            if (!st.is_object()) return;
            active_manifest  = st.value("lastManifest", "");
            auto_launch      = st.value("autoLaunch", false);
            int p            = st.value("port", 8001);
            if (p >= 1024 && p < 65535) active_port = p;
            std::string ws   = st.value("workspaceDir", "");
            std::error_code ec;
            if (!ws.empty() && fs::is_directory(ws, ec)) workspace_dir = ws;
            agentic_mode     = st.value("agenticMode", false);
            enable_tools     = st.value("enableTools", false);
            allow_file_write = st.value("allowFileWrite", false);
            if (agentic_mode || allow_file_write) enable_tools = true;

            cpu_threads      = std::clamp(st.value("cpuThreads", 0), 0, 128);
            pin_phys_cores   = st.value("pinPhysCores", true);
            ctx_size         = std::clamp(st.value("ctxSize", ctx_size), 2048, 131072);
            think_budget     = std::clamp(st.value("thinkBudget", think_budget), -1, 32768);
            if (st.contains("igpuMode") && st["igpuMode"].is_string()) {
                std::string im = st["igpuMode"].get<std::string>();
                if (im == "off" || im == "auto" || im == "0.20" || im == "0.35" || im == "0.50" || im == "1.00") {
                    igpu_mode = has_intel_igpu ? im : "off";
                }
            }

            if (st.contains("extraModelDirs") && st["extraModelDirs"].is_array()) {
                for (const auto& item : st["extraModelDirs"]) {
                    if (item.is_string() && !item.get<std::string>().empty()) {
                        extra_model_dirs.push_back(item.get<std::string>());
                    }
                }
            }
        } catch (...) {}
        // Security invariant: high-risk host shell execution ALWAYS resets OFF on cold launch
        allow_host_exec   = false;
        headless_browsing = false;
    }

    void save_state() {
        json st = {
            {"lastManifest",   active_manifest},
            {"autoLaunch",     auto_launch},
            {"port",           active_port},
            {"workspaceDir",   workspace_dir.string()},
            {"agenticMode",    agentic_mode},
            {"enableTools",    enable_tools},
            {"allowFileWrite", allow_file_write},
            {"cpuThreads",     cpu_threads},
            {"pinPhysCores",   pin_phys_cores},
            {"ctxSize",        ctx_size},
            {"thinkBudget",    think_budget},
            {"igpuMode",       igpu_mode},
            {"extraModelDirs", extra_model_dirs}
        };
        std::ofstream ofs(state_file_path);
        if (ofs.is_open()) ofs << st.dump(2);
    }

    std::string current_config_sig() const {
        std::ostringstream oss;
        oss << (int)agentic_mode << "|" << (int)enable_tools << "|" << (int)allow_file_write << "|"
            << (int)allow_host_exec << "|" << (int)headless_browsing << "|" << workspace_dir.string() << "|"
            << cpu_threads << "|" << (int)pin_phys_cores << "|" << ctx_size << "|" << think_budget << "|" << igpu_mode;
        return oss.str();
    }

    std::string security_summary_label() const {
        if (allow_host_exec || headless_browsing) {
            return "⚠️ UNSAFE HOST EXEC ENABLED (Shell / Local MCP)";
        }
        if (allow_file_write) {
            return std::string("🔧 ") + (agentic_mode ? "Agentic" : "Tools") + " + Workspace File Write";
        }
        if (enable_tools || agentic_mode) {
            return std::string("🔍 ") + (agentic_mode ? "Agentic" : "Chat + Tools") + " (Read-Only Workspace & Web Tools)";
        }
        return "🛡️ Safe Mode (Pure Chat — Tools & Host Exec Disabled)";
    }

    fs::path bundled_engine_path() const {
        std::error_code ec;
        for (const auto& cand : {
                 exe_dir / "moecher",
                 exe_dir / ".." / "build_linux_cpu" / "moecher",
                 exe_dir / ".." / "build" / "moecher",
                 exe_dir / ".." / ".." / "build_linux_cpu" / "moecher",
                 exe_dir / ".." / ".." / "build" / "moecher"}) {
            if (fs::is_regular_file(cand, ec) && access(cand.c_str(), X_OK) == 0) {
                return fs::canonical(cand, ec);
            }
        }
        return exe_dir / "moecher";
    }

    fs::path bundled_downloader_path() const {
        std::error_code ec;
        for (const auto& cand : {
                 exe_dir / "scripts" / "download_model.py",
                 exe_dir / ".." / "scripts" / "download_model.py",
                 exe_dir / ".." / ".." / "scripts" / "download_model.py"}) {
            if (fs::is_regular_file(cand, ec)) {
                return fs::canonical(cand, ec);
            }
        }
        return exe_dir / "scripts" / "download_model.py";
    }

    static std::string resolve_bin_path(const fs::path& base_dir, const std::string& rel_or_abs) {
        if (rel_or_abs.empty()) return "";
        std::error_code ec;
        fs::path p(rel_or_abs);
        if (p.is_absolute() && fs::is_regular_file(p, ec)) return p.string();
        fs::path full = base_dir / p;
        if (fs::is_regular_file(full, ec)) return full.string();
        fs::path up2 = base_dir / ".." / ".." / p;
        if (fs::is_regular_file(up2, ec)) return fs::canonical(up2, ec).string();
        return "";
    }

    bool inspect_manifest(const fs::path& mf_path, DiscoveredModelInfo& out) const {
        std::error_code ec;
        if (!fs::is_regular_file(mf_path, ec)) return false;
        std::string fname = mf_path.filename().string();
        if (fname.rfind("moecher_manifest", 0) != 0 || mf_path.extension() != ".json") return false;

        std::ifstream ifs(mf_path);
        if (!ifs.is_open()) return false;
        json j;
        try { ifs >> j; } catch (...) { return false; }
        if (!j.is_object() || !j.contains("model_config") || !j["model_config"].is_object()) return false;

        const auto& mc = j["model_config"];
        fs::path base_dir = mf_path.parent_path();
        uint64_t total_bytes = 0;

        std::string dense = resolve_bin_path(base_dir, j.value("dense_bin", ""));
        if (!dense.empty()) {
            total_bytes += fs::file_size(dense, ec);
        } else if (j.contains("gguf_shard1") && j["gguf_shard1"].is_string()) {
            std::string s1 = resolve_bin_path(base_dir, j.value("gguf_shard1", ""));
            if (s1.empty()) return false;
            total_bytes += fs::file_size(s1, ec);
            std::string s2 = resolve_bin_path(base_dir, j.value("gguf_shard2", ""));
            if (!s2.empty()) total_bytes += fs::file_size(s2, ec);
        } else {
            return false;
        }

        int n_routed = mc.value("n_routed_experts", 0);
        std::string edtype = mc.value("expert_dtype", "");
        if (n_routed > 0 && edtype != "mixed_nvfp4_iq2") {
            std::string exp_bin = j.value("expert_bin", "");
            if (!exp_bin.empty()) {
                std::string exp_res = resolve_bin_path(base_dir, exp_bin);
                if (exp_res.empty()) return false;
                total_bytes += fs::file_size(exp_res, ec);
            }
        }
        for (const char* opt_k : {"ple_bin", "vision_bin", "mmproj_gguf"}) {
            if (j.contains(opt_k) && j[opt_k].is_string()) {
                std::string p = resolve_bin_path(base_dir, j[opt_k].get<std::string>());
                if (!p.empty()) total_bytes += fs::file_size(p, ec);
            }
        }

        std::string name = mc.value("model_name", "");
        if (name.empty()) name = mc.value("model_id", "");
        if (name.empty()) name = base_dir.filename().string();

        std::string stem = mf_path.stem().string();
        if (stem.rfind("moecher_manifest_", 0) == 0 && stem.size() > 17) {
            std::string variant = stem.substr(17);
            if (name.find(variant) == std::string::npos) name += " [" + variant + "]";
        }

        out.manifest     = fs::canonical(mf_path, ec).string();
        out.name         = name;
        out.architecture = mc.value("architecture", "moe");
        out.dtype        = !edtype.empty() ? edtype : (n_routed > 0 ? "iq2" : "dense");
        out.size_gb      = std::round(((double)total_bytes / (1024.0 * 1024.0 * 1024.0)) * 10.0) / 10.0;
        out.vision       = mc.value("has_vision", false) || j.contains("visual_config") ||
                           j.contains("vision_bin") || j.contains("mmproj_gguf");
        return true;
    }

    void rescan_models() {
        std::error_code ec;
        const char* home_env = std::getenv("HOME");
        fs::path home = (home_env && home_env[0]) ? fs::path(home_env) : fs::current_path();

        std::vector<fs::path> roots;
        for (const auto& c : {
                 models_dir,
                 exe_dir / "models",
                 exe_dir / ".." / "models",
                 home / "MinnieTheMoEcher" / "models",
                 home / "Moecher" / "models",
                 home / "Models"}) {
            if (fs::is_directory(c, ec)) roots.push_back(c);
        }
        for (const auto& extra : extra_model_dirs) {
            if (fs::is_directory(extra, ec)) roots.push_back(extra);
        }

        std::set<std::string> seen;
        std::vector<DiscoveredModelInfo> found;

        auto try_mf = [&](const fs::path& p) {
            std::error_code cec;
            if (!fs::is_regular_file(p, cec)) return;
            std::string canon = fs::canonical(p, cec).string();
            if (canon.empty() || !seen.insert(canon).second) return;
            DiscoveredModelInfo info;
            if (inspect_manifest(canon, info)) found.push_back(info);
        };

        for (const auto& root : roots) {
            try_mf(root / "moecher_manifest.json");
            for (const auto& e1 : fs::directory_iterator(root, ec)) {
                if (e1.path().filename().string().rfind(".", 0) == 0) continue;
                if (e1.is_regular_file(ec)) {
                    try_mf(e1.path());
                } else if (e1.is_directory(ec)) {
                    for (const auto& e2 : fs::directory_iterator(e1.path(), ec)) {
                        if (e2.is_regular_file(ec)) try_mf(e2.path());
                    }
                }
            }
        }

        std::sort(found.begin(), found.end(), [](const DiscoveredModelInfo& a, const DiscoveredModelInfo& b) {
            return a.name < b.name;
        });
        discovered_models = std::move(found);
        rebuild_quick_switch_menu();
    }

    std::string display_name_for_manifest(const std::string& mf) const {
        std::error_code ec;
        std::string canon = fs::exists(mf, ec) ? fs::canonical(mf, ec).string() : mf;
        for (const auto& m : discovered_models) {
            if (m.manifest == canon) return m.name;
        }
        return fs::path(mf).parent_path().filename().string();
    }

    void eval_js(const std::string& js) {
        if (!web_view) return;
#if WEBKIT_CHECK_VERSION(2, 40, 0)
        webkit_web_view_evaluate_javascript(web_view, js.c_str(), -1, nullptr, nullptr, nullptr, nullptr, nullptr);
#else
        webkit_web_view_run_javascript(web_view, js.c_str(), nullptr, nullptr, nullptr);
#endif
    }

    void update_security_indicators() {
        if (tray_sec_item) {
            gtk_menu_item_set_label(GTK_MENU_ITEM(tray_sec_item), security_summary_label().c_str());
        }
        if (has_tray) {
            if (engine_ready || engine_pid > 0) {
                if (allow_host_exec || headless_browsing) tray.set_label("Moecher [EXEC]");
                else if (allow_file_write)                tray.set_label("Moecher [WRITE]");
                else if (enable_tools || agentic_mode)    tray.set_label("Moecher [TOOLS]");
                else                                      tray.set_label("Moecher");
            } else {
                tray.set_label("Moecher");
            }
        }
    }

    std::string hub_state_json() const {
        const bool pending_restart = engine_ready && !launched_sig.empty() && (launched_sig != current_config_sig());
        json arr = json::array();
        for (const auto& m : discovered_models) {
            arr.push_back({
                {"manifest",     m.manifest},
                {"name",         m.name},
                {"architecture", m.architecture},
                {"dtype",        m.dtype},
                {"sizeGB",       m.size_gb},
                {"vision",       m.vision}
            });
        }
        json payload = {
            {"chip",                cpu_brand},
            {"ramGB",               ram_gb},
            {"logicalCpus",         logical_cpus},
            {"physicalCores",       (int)physical_core_ids.size()},
            {"cpuThreads",          cpu_threads},
            {"pinPhysCores",        pin_phys_cores},
            {"ctxSize",             ctx_size},
            {"thinkBudget",         think_budget},
            {"hasIntelIgpu",        has_intel_igpu},
            {"igpuOpenClReady",     igpu_opencl_ready},
            {"igpuName",            igpu_name},
            {"igpuMode",            igpu_mode},
            {"modelsDir",           models_dir.string()},
            {"workspaceDir",        workspace_dir.string()},
            {"defaultWorkspaceDir", default_workspace_dir.string()},
            {"activeManifest",      active_manifest},
            {"activeModelName",     active_model_name},
            {"activePort",          active_port},
            {"engineReady",         engine_ready},
            {"engineBooting",       (engine_pid > 0 && !engine_ready)},
            {"downloading",         (dl_pid > 0)},
            {"autoLaunch",          auto_launch},
            {"agenticMode",         agentic_mode},
            {"enableTools",         enable_tools},
            {"allowFileWrite",      allow_file_write},
            {"allowHostExec",       allow_host_exec},
            {"headlessBrowsing",    headless_browsing},
            {"pendingRestart",      pending_restart},
            {"securitySummary",     security_summary_label()},
            {"models",              arr}
        };
        return payload.dump();
    }

    void push_hub_state_to_js() {
        update_security_indicators();
        if (!showing_hub) return;
        eval_js("window.onMoecherState && window.onMoecherState(" + hub_state_json() + ");");
    }

    void append_console_to_js(const std::string& text) {
        if (!showing_hub || text.empty()) return;
        json arr = json::array({text});
        eval_js("window.onMoecherLog && window.onMoecherLog((" + arr.dump() + ")[0]);");
    }

    bool confirm_file_write_modal() {
        GtkWidget* dlg = gtk_message_dialog_new(
            GTK_WINDOW(window),
            GTK_DIALOG_MODAL,
            GTK_MESSAGE_WARNING,
            GTK_BUTTONS_NONE,
            "Enable AI File Creation & Editing in Workspace?");
        std::string detail =
            "This allows the model to create, edit, and overwrite files inside your selected Workspace Sandbox folder:\n\n" +
            workspace_dir.string() +
            "\n\nRisks:\n"
            "• Model mistakes or prompt injection from untrusted documents/web pages can modify or overwrite files inside this workspace folder.\n\n"
            "Recommendation: Point the workspace only at an isolated scratch directory or a Git-tracked project with clean commits.";
        gtk_message_dialog_format_secondary_text(GTK_MESSAGE_DIALOG(dlg), "%s", detail.c_str());
        gtk_dialog_add_buttons(GTK_DIALOG(dlg),
                               "Cancel (Keep Read-Only)", GTK_RESPONSE_CANCEL,
                               "I Understand — Allow Workspace Writes", GTK_RESPONSE_ACCEPT,
                               nullptr);
        gtk_dialog_set_default_response(GTK_DIALOG(dlg), GTK_RESPONSE_CANCEL);
        int resp = gtk_dialog_run(GTK_DIALOG(dlg));
        gtk_widget_destroy(dlg);
        return (resp == GTK_RESPONSE_ACCEPT);
    }

    bool confirm_host_exec_modal(bool is_headless) {
        GtkWidget* dlg = gtk_message_dialog_new(
            GTK_WINDOW(window),
            GTK_DIALOG_MODAL,
            GTK_MESSAGE_ERROR,
            GTK_BUTTONS_NONE,
            "%s",
            is_headless
                ? "⚠️ SECURITY WARNING: Enable Headless Browser & Host Execution?"
                : "⚠️ SECURITY WARNING: Enable Host OS Shell & Local MCP Execution?");
        const char* detail =
            "Enabling this option allows commands generated by the AI model (and local stdio MCP server processes) to execute directly on Linux under your user account!\n\n"
            "Understand the risks before proceeding:\n"
            "• Indirect prompt injection from untrusted files, repos, or web pages can trick the model into running arbitrary bash/shell commands.\n"
            "• Shell commands are NOT confined to the workspace folder — they run with your Linux user permissions.\n"
            "• Never expose a host-exec server port to untrusted networks (the launcher binds strictly to 127.0.0.1 loopback).\n\n"
            "For your safety, Host Execution automatically resets to OFF whenever you quit MinnieTheMoEcher.";
        gtk_message_dialog_format_secondary_text(GTK_MESSAGE_DIALOG(dlg), "%s", detail);
        gtk_dialog_add_buttons(GTK_DIALOG(dlg),
                               "Keep Disabled (Safe Mode)", GTK_RESPONSE_CANCEL,
                               "I Accept the Risks — Enable Host Execution", GTK_RESPONSE_ACCEPT,
                               nullptr);
        if (GtkWidget* btn = gtk_dialog_get_widget_for_response(GTK_DIALOG(dlg), GTK_RESPONSE_ACCEPT)) {
            gtk_style_context_add_class(gtk_widget_get_style_context(btn), "destructive-action");
        }
        gtk_dialog_set_default_response(GTK_DIALOG(dlg), GTK_RESPONSE_CANCEL);
        int resp = gtk_dialog_run(GTK_DIALOG(dlg));
        gtk_widget_destroy(dlg);
        return (resp == GTK_RESPONSE_ACCEPT);
    }

    void show_hub() {
        rescan_models();
        showing_hub = true;
        if (window && !engine_ready) {
            gtk_window_set_title(GTK_WINDOW(window), "MinnieTheMoEcher — Linux AI Runtime & Model Hub");
        }

        static const char* kHubHtmlPrefix = R"HTML(<!DOCTYPE html><html><head><meta charset='utf-8'><title>MinnieTheMoEcher Hub</title>
<style>
:root{color-scheme:dark;--bg:#0e1017;--card:#161a26;--card2:#1c2131;--border:#2a3147;--txt:#eef2ff;--muted:#94a3b8;--acc:#7c3aed;--acc2:#2563eb;--ok:#10b981;--warn:#f59e0b;--danger:#ef4444;}
*{box-sizing:border-box;font-family:'Ubuntu','Inter','Cantarell',system-ui,-apple-system,sans-serif;}
body{margin:0;padding:24px 32px;background:radial-gradient(circle at top right,#1e1b4b 0%,var(--bg) 52%);color:var(--txt);min-height:100vh;}
.top{display:flex;align-items:center;justify-content:space-between;gap:16px;padding-bottom:16px;border-bottom:1px solid var(--border);flex-wrap:wrap;}
.brand h1{margin:0;font-size:22px;font-weight:700;letter-spacing:-0.02em;}
.brand p{margin:4px 0 0;color:var(--muted);font-size:13px;}
.hw-pill{background:var(--card2);border:1px solid var(--border);padding:7px 13px;border-radius:999px;font-size:12.5px;color:#cbd5e1;font-weight:600;}
.bar{display:flex;align-items:center;justify-content:space-between;margin:20px 0 10px;flex-wrap:wrap;gap:10px;}
h2{font-size:13.5px;text-transform:uppercase;letter-spacing:0.06em;color:#a5b4fc;margin:0;}
.btn{border:1px solid var(--border);background:var(--card2);color:var(--txt);padding:7px 13px;border-radius:8px;font-size:12.5px;font-weight:600;cursor:pointer;transition:0.15s;}
.btn:hover{border-color:#6366f1;background:#23293d;}
.btn-primary{background:linear-gradient(135deg,var(--acc),var(--acc2));border-color:transparent;color:#fff;}
.btn-primary:hover{filter:brightness(1.1);}
.btn-ok{background:rgba(16,185,129,0.16);border-color:#059669;color:#6ee7b7;}
.btn-warn{background:rgba(245,158,11,0.18);border-color:#d97706;color:#fde68a;}
.btn-danger{background:rgba(239,68,68,0.16);border-color:#dc2626;color:#fca5a5;}
select.sel{background:#0b0e15;color:var(--txt);border:1px solid var(--border);border-radius:7px;padding:6px 10px;font-size:12px;font-weight:600;}
.sec-panel{margin-top:16px;background:rgba(22,26,38,0.92);border:1px solid var(--border);border-radius:12px;padding:16px 18px;}
.sec-head{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:12px;}
.sec-pill{font-size:12px;font-weight:700;padding:5px 12px;border-radius:999px;border:1px solid #334155;}
.sec-safe{background:rgba(16,185,129,0.14);color:#6ee7b7;border-color:#059669;}
.sec-tools{background:rgba(59,130,246,0.15);color:#93c5fd;border-color:#2563eb;}
.sec-write{background:rgba(245,158,11,0.16);color:#fcd34d;border-color:#d97706;}
.sec-exec{background:rgba(239,68,68,0.18);color:#fca5a5;border-color:#dc2626;}
.perm-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(265px,1fr));gap:10px;}
.perm-item{background:var(--card2);border:1px solid var(--border);border-radius:10px;padding:11px 13px;display:flex;align-items:flex-start;gap:10px;cursor:pointer;}
.perm-item.danger{border-color:rgba(239,68,68,0.45);background:rgba(127,29,29,0.14);}
.perm-item.warn{border-color:rgba(245,158,11,0.45);}
.perm-item input{margin-top:3px;transform:scale(1.1);cursor:pointer;}
.perm-title{font-size:13px;font-weight:650;display:flex;align-items:center;gap:6px;flex-wrap:wrap;}
.perm-desc{font-size:11.5px;color:var(--muted);margin-top:3px;line-height:1.4;}
.ws-row{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-top:12px;padding-top:12px;border-top:1px solid var(--border);flex-wrap:wrap;}
.ws-path{font-family:'Ubuntu Mono','JetBrains Mono',monospace;font-size:11.5px;color:#cbd5e1;background:#0b0e15;border:1px solid var(--border);padding:6px 10px;border-radius:7px;flex:1;min-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.risk-banner{margin-top:12px;padding:11px 14px;border-radius:10px;font-size:12px;line-height:1.45;display:none;}
.risk-banner.warn{display:block;background:rgba(245,158,11,0.12);border:1px solid #d97706;color:#fde68a;}
.risk-banner.danger{display:block;background:rgba(239,68,68,0.14);border:1px solid #dc2626;color:#fecaca;}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(355px,1fr));gap:14px;margin-top:10px;}
.card{background:rgba(22,26,38,0.88);border:1px solid var(--border);border-radius:12px;padding:16px;display:flex;flex-direction:column;justify-content:space-between;gap:12px;}
.card h3{margin:0;font-size:15.5px;font-weight:650;line-height:1.3;}
.meta{font-size:12px;color:var(--muted);margin-top:4px;line-height:1.45;word-break:break-word;}
.badges{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px;}
.badge{font-size:11px;padding:2px 8px;border-radius:999px;background:#232a3e;color:#cbd5e1;border:1px solid #334155;font-weight:600;}
.badge-rec{background:rgba(16,185,129,0.16);color:#6ee7b7;border-color:#059669;}
.badge-vis{background:rgba(59,130,246,0.16);color:#93c5fd;border-color:#2563eb;}
.badge-risk{background:rgba(239,68,68,0.2);color:#fca5a5;border-color:#dc2626;}
.badge-med{background:rgba(245,158,11,0.18);color:#fcd34d;border-color:#d97706;}
.actions{display:flex;gap:8px;align-items:center;justify-content:flex-end;flex-wrap:wrap;}
.empty{background:rgba(22,26,38,0.6);border:1px dashed var(--border);border-radius:12px;padding:20px;color:var(--muted);font-size:13.5px;}
.console-box{margin-top:16px;background:#090b10;border:1px solid var(--border);border-radius:12px;padding:14px;display:none;}
.console-box.visible{display:block;}
.console-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;font-size:12.5px;color:#a5b4fc;font-weight:600;}
pre{margin:0;max-height:210px;overflow:auto;font-family:'Ubuntu Mono','JetBrains Mono',monospace;font-size:11.5px;color:#cbd5e1;white-space:pre-wrap;line-height:1.45;}
label.chk{font-size:12.5px;color:var(--muted);display:flex;align-items:center;gap:6px;cursor:pointer;}
</style></head><body>
<div class='top'>
  <div class='brand'><h1>⚡ MinnieTheMoEcher</h1><p>Native Linux x86_64 AVX2 / AVX-VNNI / AVX-512 + Intel UHD iGPU Inference Engine &amp; Agentic Workbench</p></div>
  <div style='display:flex;gap:10px;align-items:center;flex-wrap:wrap;'>
    <div id='hwPill' class='hw-pill'>Detecting Linux CPU...</div>
    <button id='restartApplyBtn' class='btn btn-warn' style='display:none;' onclick='post("restartActive",{})'>↻ Restart Server to Apply Changes</button>
    <button id='backToChatBtn' class='btn btn-ok' style='display:none;' onclick='post("openChat",{})'>Return to Running Chat →</button>
  </div>
</div>

<div class='sec-panel'>
  <div class='sec-head'>
    <div><h2>Runtime Mode, Agentic &amp; Tooling Permissions</h2><div style='font-size:12px;color:var(--muted);margin-top:3px;'>Safe Chat Mode is active by default. Enable Agentic &amp; Tooling options below only for capabilities you trust.</div></div>
    <div style='display:flex;gap:8px;align-items:center;'>
      <span id='secPill' class='sec-pill sec-safe'>🛡️ Safe Mode</span>
      <button class='btn' onclick='post("resetSafeMode",{})'>Reset to Safe Mode</button>
    </div>
  </div>
  <div class='perm-grid'>
    <label class='perm-item'>
      <input type='checkbox' id='chkTools' onchange='post("setPerm",{field:"enableTools",value:this.checked})'>
      <div><div class='perm-title'>Enable Tool Calling (Read &amp; Web) <span class='badge'>Low Risk</span></div>
      <div class='perm-desc'>Enables tool schemas: read/search files inside Workspace Sandbox, web search/fetch, and configured HTTP MCP tools (<code>--tools</code>).</div></div>
    </label>
    <label class='perm-item'>
      <input type='checkbox' id='chkAgentic' onchange='post("setPerm",{field:"agenticMode",value:this.checked})'>
      <div><div class='perm-title'>Autonomous Agentic Mode <span class='badge'>Multi-Step</span></div>
      <div class='perm-desc'>Disables chat intent-gating so the model autonomously plans and chains up to 25 sequential tool calls per turn (<code>--mode agentic</code>).</div></div>
    </label>
    <label id='cardWrite' class='perm-item'>
      <input type='checkbox' id='chkWrite' onchange='post("setPerm",{field:"allowFileWrite",value:this.checked})'>
      <div><div class='perm-title'>Workspace File Write &amp; Edit <span class='badge badge-med'>Medium Risk</span></div>
      <div class='perm-desc'>Allows creating, editing, and overwriting files strictly inside the Workspace Sandbox directory below (<code>--allow-file-write</code>).</div></div>
    </label>
    <label id='cardExec' class='perm-item'>
      <input type='checkbox' id='chkExec' onchange='post("setPerm",{field:"allowHostExec",value:this.checked})'>
      <div><div class='perm-title'>Host OS Shell &amp; Local MCP <span class='badge badge-risk'>High Risk</span></div>
      <div class='perm-desc'>Allows AI-generated Linux bash commands and local stdio MCP child processes to execute under your user account (<code>--allow-host-exec</code>).</div></div>
    </label>
    <label id='cardHeadless' class='perm-item'>
      <input type='checkbox' id='chkHeadless' onchange='post("setPerm",{field:"headlessBrowsing",value:this.checked})'>
      <div><div class='perm-title'>Headless Browser Automation <span class='badge badge-risk'>High Risk</span></div>
      <div class='perm-desc'>Spawns a local headless browser for client-rendered JS web pages; implies host process execution (<code>--headless-browsing</code>).</div></div>
    </label>
  </div>

  <div class='ws-row'>
    <span style='font-size:12px;font-weight:600;color:#cbd5e1;'>CPU &amp; Context Tuning:</span>
    <label style='font-size:12px;color:var(--muted);'>Threads:
      <select id='selThreads' class='sel' onchange='post("setTuning",{cpuThreads:parseInt(this.value,10)})'></select>
    </label>
    <label class='chk'><input type='checkbox' id='chkPinPhys' onchange='post("setTuning",{pinPhysCores:this.checked})'> Pin to physical cores (skip HT/SMT)</label>
    <label style='font-size:12px;color:var(--muted);'>Context:
      <select id='selCtx' class='sel' onchange='post("setTuning",{ctxSize:parseInt(this.value,10)})'>
        <option value='4096'>4,096</option>
        <option value='8192'>8,192</option>
        <option value='16384'>16,384 (Recommended 64GB)</option>
        <option value='32768'>32,768</option>
      </select>
    </label>
    <label style='font-size:12px;color:var(--muted);'>Thinking Budget:
      <select id='selBudget' class='sel' onchange='post("setTuning",{thinkBudget:parseInt(this.value,10)})'>
        <option value='0'>Off (0 — Instant Output)</option>
        <option value='512'>Fast Coding (512 tok)</option>
        <option value='1024'>Balanced (1,024 tok)</option>
        <option value='2048'>Deep Analysis (2,048 tok)</option>
        <option value='8192'>Max Reasoning (8,192 tok)</option>
        <option value='-1'>Model Default</option>
      </select>
    </label>
    <label id='lblIgpu' style='font-size:12px;color:var(--muted);'>Intel UHD iGPU:
      <select id='selIgpu' class='sel' onchange='post("setTuning",{igpuMode:this.value})'>
        <option value='auto'>Auto Hybrid CPU + iGPU (Recommended)</option>
        <option value='off'>Off (Pure CPU Only)</option>
        <option value='0.20'>20% iGPU / 80% CPU Split</option>
        <option value='0.35'>35% iGPU / 65% CPU Split</option>
        <option value='0.50'>50% iGPU / 50% CPU Split</option>
        <option value='1.00'>100% iGPU Full Offload</option>
      </select>
    </label>
  </div>
  <div id='igpuHint' class='risk-banner warn' style='display:none;margin-top:8px;'></div>

  <div class='ws-row'>
    <span style='font-size:12px;font-weight:600;color:#cbd5e1;'>Workspace Sandbox Folder:</span>
    <div id='wsPath' class='ws-path'></div>
    <button class='btn' onclick='post("chooseWorkspace",{})'>Choose Folder...</button>
    <button class='btn' onclick='post("resetWorkspace",{})'>Default Sandbox</button>
    <button class='btn' onclick='post("openWorkspaceDir",{})'>Open</button>
  </div>
  <div id='riskBanner' class='risk-banner'></div>
</div>

<div id='consoleBox' class='console-box'>
  <div class='console-head'><span id='consoleTitle'>Activity Output</span><button id='cancelTaskBtn' class='btn btn-danger' style='padding:4px 10px;font-size:11.5px;' onclick='post("cancelTask",{})'>Stop</button></div>
  <pre id='consolePre'></pre>
</div>

<div class='bar'>
  <h2>Installed Local Models</h2>
  <div style='display:flex;gap:12px;align-items:center;flex-wrap:wrap;'>
    <label class='chk'><input type='checkbox' id='autoChk' onchange='post("setAutoLaunch",{value:this.checked})'> Auto-launch last model on app startup</label>
    <button class='btn' onclick='post("addFolder",{})'>+ Add Existing Model Folder...</button>
    <button class='btn' onclick='post("openModelsDir",{})'>Open Models Folder</button>
    <button class='btn' onclick='post("rescan",{})'>Rescan</button>
  </div>
</div>
<div id='localContainer'></div>

<div class='bar' style='margin-top:26px;'>
  <h2>1-Click Download from Hugging Face</h2>
  <span id='destLabel' style='font-size:12px;color:var(--muted);'></span>
</div>
<div id='catalogGrid' class='grid'></div>

<script>
const CATALOG=[
  {key:'qwen4_16g',name:'Qwen4 35B-A3B Vision + NextN MTP (16G_FAST)',desc:'Hybrid Gated DeltaNet + Sparse QSA + 256 Experts (IQ3_XXS/IQ2_XS) + ViT + Lossless NextN MTP. Fastest pure-CPU decode (~22-32 tok/s on i9-13950HX).',size:'~24.8 GB (14.1 GB active RAM)',minRam:24,vision:true},
  {key:'qwen4_q4',name:'Qwen4 35B-A3B Vision + NextN MTP (Q4_K)',desc:'Higher-precision Q4_K expert pack for 48-64GB+ RAM machines. Best accuracy for coding, business analysis, doc parsing, and Jira ticket generation.',size:'~32.1 GB',minRam:48,vision:true},
  {key:'qwen_13g',name:'Qwen 3.8 27B Vision (13G Compact)',desc:'Dense 27B multimodal model with DeltaNet linear attention + MTP speculative decoding for 16GB-32GB systems.',size:'~13.8 GB',minRam:16,vision:true},
  {key:'nemotron',name:'NVIDIA Nemotron 3.5 Lightning (30B-A3B + Vision)',desc:'Hybrid Mamba-2 SSM + GQA + ReLU² MoE (3B active) with FrankensTin Vision delegate.',size:'~21.6 GB',minRam:32,vision:true},
  {key:'nemotron_bolt_24gb',name:'NVIDIA Nemotron 3.5 Bolt (74B-A9B IQ2_XXS)',desc:'74B-parameter hybrid Mamba-2 + MoE compressed to ~30 GB for 48-64GB+ RAM systems.',size:'~30.0 GB',minRam:48,vision:false},
  {key:'qwen_flash_next',name:'Qwen 3.8 Flash-Next (GSQ-RCO-IQ1_M + DFlash2)',desc:'125B+ class MoE with PLE N-gram MMap and DFlash2 block speculative drafter (64GB+ RAM).',size:'~55.2 GB',minRam:64,vision:true}
];
function post(action,data){
  window.webkit.messageHandlers.moecherHost.postMessage(JSON.stringify(Object.assign({action},data||{})));
}
function esc(s){return String(s||'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
window.onMoecherLog=function(txt){
  const box=document.getElementById('consoleBox'); box.classList.add('visible');
  const pre=document.getElementById('consolePre'); pre.textContent += txt;
  if(pre.textContent.length>28000) pre.textContent=pre.textContent.slice(-28000);
  pre.scrollTop=pre.scrollHeight;
};
window.onMoecherState=function(st){
  const igpuTag = st.hasIntelIgpu ? (' • ' + st.igpuName + (st.igpuMode !== 'off' ? ' [iGPU ON]' : ' [iGPU OFF]')) : '';
  document.getElementById('hwPill').textContent = st.chip + ' • ' + st.physicalCores + 'C/' + st.logicalCpus + 'T • ' + st.ramGB + ' GB RAM' + igpuTag;
  document.getElementById('autoChk').checked = !!st.autoLaunch;
  document.getElementById('destLabel').textContent = 'Downloads save to: ' + st.modelsDir;
  document.getElementById('wsPath').textContent = st.workspaceDir;
  document.getElementById('backToChatBtn').style.display = st.engineReady ? 'inline-block' : 'none';
  document.getElementById('restartApplyBtn').style.display = st.pendingRestart ? 'inline-block' : 'none';

  const selT = document.getElementById('selThreads');
  if(selT.options.length === 0){
    const autoOpt = document.createElement('option');
    autoOpt.value = '0';
    autoOpt.textContent = 'Auto (' + st.physicalCores + ' physical cores)';
    selT.appendChild(autoOpt);
    for(const t of [4,6,8,10,12,14,16,20,24,28,32]){
      if(t <= st.logicalCpus){
        const o = document.createElement('option');
        o.value = String(t);
        o.textContent = t + ' threads';
        selT.appendChild(o);
      }
    }
  }
  selT.value = String(st.cpuThreads || 0);
  document.getElementById('chkPinPhys').checked = !!st.pinPhysCores;
  document.getElementById('selCtx').value = String(st.ctxSize || 16384);
  document.getElementById('selBudget').value = String(st.thinkBudget);
  const lblIgpu = document.getElementById('lblIgpu');
  const selIgpu = document.getElementById('selIgpu');
  const igpuHint = document.getElementById('igpuHint');
  if(lblIgpu && selIgpu){
    lblIgpu.style.display = st.hasIntelIgpu ? 'inline-block' : 'none';
    selIgpu.value = st.igpuMode || 'off';
  }
  if(igpuHint){
    if(st.hasIntelIgpu && st.igpuMode !== 'off' && !st.igpuOpenClReady){
      igpuHint.style.display = 'block';
      igpuHint.innerHTML = '<b>💡 Intel UHD iGPU detected, but Intel OpenCL runtime is not installed yet:</b> Run <code>sudo apt-get install -y intel-opencl-icd ocl-icd-libopencl1</code> to activate zero-copy Intel UHD iGPU co-execution (running safe pure-CPU fallback until installed).';
    } else {
      igpuHint.style.display = 'none';
      igpuHint.innerHTML = '';
    }
  }

  document.getElementById('chkTools').checked = !!st.enableTools;
  document.getElementById('chkAgentic').checked = !!st.agenticMode;
  document.getElementById('chkWrite').checked = !!st.allowFileWrite;
  document.getElementById('chkExec').checked = !!st.allowHostExec;
  document.getElementById('chkHeadless').checked = !!st.headlessBrowsing;
  document.getElementById('cardWrite').className = 'perm-item' + (st.allowFileWrite ? ' warn' : '');
  document.getElementById('cardExec').className = 'perm-item' + (st.allowHostExec ? ' danger' : '');
  document.getElementById('cardHeadless').className = 'perm-item' + (st.headlessBrowsing ? ' danger' : '');
  const pill = document.getElementById('secPill');
  pill.textContent = st.securitySummary;
  const rb = document.getElementById('riskBanner');
  if(st.allowHostExec || st.headlessBrowsing){
    pill.className = 'sec-pill sec-exec';
    rb.className = 'risk-banner danger';
    rb.innerHTML = '<b>⚠️ HIGH-RISK HOST EXECUTION ACTIVE:</b> Model-generated shell commands and local stdio MCP servers can run directly on Linux with your user permissions (not confined to the workspace folder). Prompt injection from untrusted files or web pages can execute arbitrary commands. Host execution automatically resets to OFF when you quit the app.';
  } else if(st.allowFileWrite){
    pill.className = 'sec-pill sec-write';
    rb.className = 'risk-banner warn';
    rb.innerHTML = '<b>🔧 WORKSPACE FILE WRITE ENABLED:</b> The model can create, edit, and overwrite files inside <code>'+esc(st.workspaceDir)+'</code>. Host OS shell execution remains blocked. Use a dedicated scratch folder or a Git-tracked project.';
  } else if(st.enableTools || st.agenticMode){
    pill.className = 'sec-pill sec-tools';
    rb.className = 'risk-banner';
    rb.innerHTML = '';
  } else {
    pill.className = 'sec-pill sec-safe';
    rb.className = 'risk-banner';
    rb.innerHTML = '';
  }
  const box=document.getElementById('consoleBox');
  if(st.engineBooting){ box.classList.add('visible'); document.getElementById('consoleTitle').textContent='Starting Model Server ('+st.activeModelName+')...'; }
  else if(st.downloading){ box.classList.add('visible'); document.getElementById('consoleTitle').textContent='Downloading Model from Hugging Face...'; }
  const lc=document.getElementById('localContainer');
  if(!st.models || st.models.length===0){
    lc.innerHTML="<div class='empty'>No local models found yet. Click <b>Download from HF</b> on a recommended package below, or click <b>+ Add Existing Model Folder...</b> if you already have weights on disk.</div>";
  } else {
    let h="<div class='grid'>";
    for(const m of st.models){
      const active = st.engineReady && st.activeManifest===m.manifest;
      h += `<div class='card'><div><h3>${esc(m.name)}</h3><div class='meta'>${esc(m.manifest)}</div>` +
           `<div class='badges'><span class='badge'>${esc(m.architecture)}</span><span class='badge'>${esc(m.dtype)}</span><span class='badge'>${m.sizeGB} GB</span>` +
           (m.vision?"<span class='badge badge-vis'>Vision</span>":"") + (active?"<span class='badge badge-rec'>● Running</span>":"") + `</div></div>` +
           `<div class='actions'><button class='btn' onclick='post("reveal",{path:${JSON.stringify(m.manifest)}})'>Open Folder</button>` +
           (active && st.pendingRestart ? `<button class='btn btn-warn' onclick='post("restartActive",{})'>↻ Restart with New Settings</button>` : '') +
           (active ? `<button class='btn btn-ok' onclick='post("openChat",{})'>Open Workbench →</button>`
                   : `<button class='btn btn-primary' onclick='post("launch",{manifest:${JSON.stringify(m.manifest)},name:${JSON.stringify(m.name)}})'>Launch Server</button>`) +
           `</div></div>`;
    }
    h += '</div>'; lc.innerHTML = h;
  }
  let ch='';
  for(const c of CATALOG){
    const rec = (st.ramGB >= 48 && (c.key==='qwen4_16g' || c.key==='qwen4_q4')) ||
                (st.ramGB >= 24 && st.ramGB < 48 && c.key==='qwen4_16g') ||
                (st.ramGB < 24 && c.key==='qwen_13g');
    const fits = st.ramGB >= c.minRam;
    ch += `<div class='card'><div><h3>${esc(c.name)}</h3><div class='meta'>${esc(c.desc)}</div>` +
          `<div class='badges'><span class='badge'>${esc(c.size)}</span>` +
          (rec?"<span class='badge badge-rec'>★ Recommended for your PC</span>":"") +
          (!fits?`<span class='badge' style='color:#fcd34d;border-color:#b45309;'>${c.minRam}GB+ RAM ideal</span>`:'') +
          (c.vision?"<span class='badge badge-vis'>Vision</span>":'') + `</div></div>` +
          `<div class='actions'><button class='btn btn-primary' ${st.downloading?'disabled':''} onclick='post("download",{key:${JSON.stringify(c.key)}})'>${st.downloading?'Downloading...':'Download from HF'}</button></div></div>`;
  }
  document.getElementById('catalogGrid').innerHTML = ch;
};
window.onMoecherState()HTML";

        std::string html = std::string(kHubHtmlPrefix) + hub_state_json() + ");</script></body></html>";
        webkit_web_view_load_html(web_view, html.c_str(), "http://localhost/");
    }

    void load_active_workbench() {
        if (!engine_ready || !web_view) return;
        showing_hub = false;
        std::string url = "http://127.0.0.1:" + std::to_string(active_port) + "/";
        webkit_web_view_load_uri(web_view, url.c_str());
    }

    static gboolean drain_pipe_channel(GIOChannel* source, GIOCondition cond, MoecherLinuxLauncher* self, guint* tag_slot, bool normalize_cr) {
        if (cond & (G_IO_IN | G_IO_PRI)) {
            gchar buf[4096];
            while (true) {
                gsize bytes_read = 0;
                GError* err = nullptr;
                GIOStatus st = g_io_channel_read_chars(source, buf, sizeof(buf) - 1, &bytes_read, &err);
                if (err) g_error_free(err);
                if (bytes_read > 0) {
                    std::string s(buf, bytes_read);
                    if (normalize_cr) std::replace(s.begin(), s.end(), '\r', '\n');
                    self->append_console_to_js(s);
                }
                if (st == G_IO_STATUS_AGAIN) break;
                if (st == G_IO_STATUS_EOF || st == G_IO_STATUS_ERROR || bytes_read == 0) {
                    if (tag_slot) *tag_slot = 0;
                    return FALSE;
                }
            }
        }
        if (cond & (G_IO_HUP | G_IO_ERR | G_IO_NVAL)) {
            if (tag_slot) *tag_slot = 0;
            return FALSE;
        }
        return TRUE;
    }

    static gboolean on_engine_pipe_io(GIOChannel* source, GIOCondition cond, gpointer data) {
        auto* self = static_cast<MoecherLinuxLauncher*>(data);
        guint* slot = (source == self->engine_err_io) ? &self->engine_err_io_tag : &self->engine_io_tag;
        return drain_pipe_channel(source, cond, self, slot, /*normalize_cr=*/false);
    }

    static std::string format_wait_status(gint status) {
        if (WIFEXITED(status)) {
            return "code " + std::to_string(WEXITSTATUS(status));
        }
        if (WIFSIGNALED(status)) {
            int sig = WTERMSIG(status);
            const char* sname = strsignal(sig);
            return "signal " + std::to_string(sig) + (sname ? (std::string(" (") + sname + ")") : "");
        }
        return "status " + std::to_string(status);
    }

    static void on_engine_child_exit(GPid pid, gint status, gpointer data) {
        auto* self = static_cast<MoecherLinuxLauncher*>(data);
        g_spawn_close_pid(pid);
        if (self->engine_pid != pid) return;
        self->engine_pid   = 0;
        self->engine_watch = 0;
        g_child_engine_pid = 0;
        // Drain any remaining buffered stdout/stderr lines before tearing down channels
        if (self->engine_io) {
            (void)drain_pipe_channel(self->engine_io, G_IO_IN, self, &self->engine_io_tag, false);
        }
        if (self->engine_err_io) {
            (void)drain_pipe_channel(self->engine_err_io, G_IO_IN, self, &self->engine_err_io_tag, false);
        }
        if (self->engine_io_tag) { g_source_remove(self->engine_io_tag); self->engine_io_tag = 0; }
        if (self->engine_io) { g_io_channel_unref(self->engine_io); self->engine_io = nullptr; }
        if (self->engine_err_io_tag) { g_source_remove(self->engine_err_io_tag); self->engine_err_io_tag = 0; }
        if (self->engine_err_io) { g_io_channel_unref(self->engine_err_io); self->engine_err_io = nullptr; }
        if (self->is_quitting) return;

        self->engine_ready = false;
        if (self->health_timer) {
            g_source_remove(self->health_timer);
            self->health_timer = 0;
        }
        if (self->tray_status_item) {
            gtk_menu_item_set_label(GTK_MENU_ITEM(self->tray_status_item), "○ Server Stopped");
        }
        if (self->window) {
            gtk_window_set_title(GTK_WINDOW(self->window), "MinnieTheMoEcher — Model Hub");
        }
        self->update_security_indicators();
        self->rebuild_quick_switch_menu();
        if (!self->showing_hub) self->show_hub();
        self->append_console_to_js("\n[Engine exited with " + format_wait_status(status) + "]\n");
        self->push_hub_state_to_js();
    }

    static gboolean on_poll_health(gpointer data) {
        auto* self = static_cast<MoecherLinuxLauncher*>(data);
        if (self->engine_pid <= 0) {
            self->health_timer = 0;
            return FALSE;
        }
        if (ProbeLocalHttp200(self->active_port)) {
            self->engine_ready = true;
            self->health_timer = 0;
            std::string tray_lbl = "● " + self->active_model_name + " (127.0.0.1:" + std::to_string(self->active_port) + ")";
            if (self->tray_status_item) {
                gtk_menu_item_set_label(GTK_MENU_ITEM(self->tray_status_item), tray_lbl.c_str());
            }
            std::string tag = (self->allow_host_exec || self->headless_browsing) ? " [HOST EXEC]"
                            : (self->allow_file_write ? " [Agentic/Write]"
                            : ((self->enable_tools || self->agentic_mode) ? " [Tools]" : ""));
            std::string win_title = "MinnieTheMoEcher — " + self->active_model_name + tag +
                                    " (http://127.0.0.1:" + std::to_string(self->active_port) + ")";
            if (self->window) gtk_window_set_title(GTK_WINDOW(self->window), win_title.c_str());
            self->update_security_indicators();
            self->rebuild_quick_switch_menu();
            self->load_active_workbench();
            return FALSE;
        }
        return TRUE;
    }

    static void child_setup_pin_physical_cores(gpointer user_data) {
        auto* phys = static_cast<std::vector<int>*>(user_data);
        if (!phys || phys->empty()) return;
        cpu_set_t mask;
        CPU_ZERO(&mask);
        for (int c : *phys) {
            if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &mask);
        }
        (void)sched_setaffinity(0, sizeof(mask), &mask);
    }

    void stop_engine() {
        if (health_timer) { g_source_remove(health_timer); health_timer = 0; }
        if (engine_io_tag) { g_source_remove(engine_io_tag); engine_io_tag = 0; }
        if (engine_io) { g_io_channel_unref(engine_io); engine_io = nullptr; }
        if (engine_err_io_tag) { g_source_remove(engine_err_io_tag); engine_err_io_tag = 0; }
        if (engine_err_io) { g_io_channel_unref(engine_err_io); engine_err_io = nullptr; }
        if (engine_watch) { g_source_remove(engine_watch); engine_watch = 0; }
        if (engine_pid > 0) {
            pid_t p = engine_pid;
            engine_pid = 0;
            g_child_engine_pid = 0;
            kill(p, SIGTERM);
            for (int i = 0; i < 30; ++i) {
                int st = 0;
                if (waitpid(p, &st, WNOHANG) == p) { p = 0; break; }
                usleep(100000);
            }
            if (p > 0) {
                kill(p, SIGKILL);
                int st = 0;
                (void)waitpid(p, &st, 0);
            }
        }
        engine_ready = false;
        launched_sig.clear();
        if (tray_status_item) {
            gtk_menu_item_set_label(GTK_MENU_ITEM(tray_status_item), "○ Server Idle — Select a Model");
        }
        update_security_indicators();
        rebuild_quick_switch_menu();
    }

    void start_engine(const std::string& manifest_path, const std::string& display_name) {
        stop_engine();

        fs::path engine_exe = bundled_engine_path();
        if (access(engine_exe.c_str(), X_OK) != 0) {
            append_console_to_js("[ERROR] Engine binary not found or not executable at " + engine_exe.string() + "\n");
            return;
        }

        std::error_code ec;
        fs::create_directories(workspace_dir, ec);

        active_port       = PickAvailablePort(active_port > 0 ? active_port : 8001);
        active_manifest   = fs::exists(manifest_path, ec) ? fs::canonical(manifest_path, ec).string() : manifest_path;
        active_model_name = !display_name.empty() ? display_name : "Model";
        engine_ready      = false;
        launched_sig      = current_config_sig();
        save_state();

        const int target_threads = (cpu_threads > 0) ? cpu_threads : std::clamp((int)physical_core_ids.size(), 2, 32);

        std::vector<std::string> argv_str = {
            engine_exe.string(),
            "-m", active_manifest,
            "--host", "127.0.0.1",
            "--port", std::to_string(active_port),
            "--proxy-port", std::to_string(active_port + 1),
            "--ctx", std::to_string(ctx_size),
            "--workspace", workspace_dir.string(),
            "--log", log_file_path.string(),
            "--mode", agentic_mode ? "agentic" : "chat"
        };
        if (think_budget >= 0) {
            argv_str.push_back("--budget");
            argv_str.push_back(std::to_string(think_budget));
        }
        if (enable_tools || agentic_mode || allow_file_write || allow_host_exec || headless_browsing) {
            argv_str.push_back("--tools");
        } else {
            argv_str.push_back("--no-tools");
        }
        if (allow_file_write)   argv_str.push_back("--allow-file-write");
        if (allow_host_exec)    argv_str.push_back("--allow-host-exec");
        if (headless_browsing) argv_str.push_back("--headless-browsing");
        if (has_intel_igpu && igpu_mode != "off") {
            argv_str.push_back("--igpu");
            if (igpu_mode != "auto") {
                argv_str.push_back("--igpu-ratio");
                argv_str.push_back(igpu_mode);
            }
        } else {
            argv_str.push_back("--no-igpu");
        }

        std::vector<char*> argv_c;
        for (auto& s : argv_str) argv_c.push_back(s.data());
        argv_c.push_back(nullptr);

        gchar** envp = g_get_environ();
        envp = g_environ_setenv(envp, "MOECHER_MODELS_DIR", models_dir.c_str(), TRUE);
        envp = g_environ_setenv(envp, "MOECHER_CPU_THREADS", std::to_string(target_threads).c_str(), TRUE);

        if (tray_status_item) {
            std::string lbl = "◐ Loading " + active_model_name + "...";
            gtk_menu_item_set_label(GTK_MENU_ITEM(tray_status_item), lbl.c_str());
        }
        if (window) {
            std::string t = "MinnieTheMoEcher — Loading " + active_model_name + "...";
            gtk_window_set_title(GTK_WINDOW(window), t.c_str());
        }
        update_security_indicators();
        if (!showing_hub) show_hub();

        eval_js("if(document.getElementById('consolePre')) document.getElementById('consolePre').textContent='';");
        std::ostringstream hdr;
        hdr << ">>> Launching " << active_model_name << "\n"
            << ">>> Security: " << security_summary_label() << "\n"
            << ">>> CPU Tuning: " << target_threads << " threads"
            << (pin_phys_cores ? " (pinned to physical cores)" : "")
            << " | ctx=" << ctx_size
            << " | thinking_budget=" << (think_budget < 0 ? "default" : std::to_string(think_budget))
            << " | intel_uhd_igpu=" << (has_intel_igpu ? igpu_mode : "not_detected") << "\n"
            << ">>> Workspace: " << workspace_dir.string() << "\n"
            << ">>> Local OpenAI API: http://127.0.0.1:" << active_port << "/v1\n\n";
        append_console_to_js(hdr.str());

        gint out_fd = -1, err_fd = -1;
        GPid child_pid = 0;
        GError* err = nullptr;
        gboolean ok = g_spawn_async_with_pipes(
            data_dir.c_str(),
            argv_c.data(),
            envp,
            (GSpawnFlags)(G_SPAWN_DO_NOT_REAP_CHILD),
            pin_phys_cores ? child_setup_pin_physical_cores : nullptr,
            pin_phys_cores ? static_cast<gpointer>(&physical_core_ids) : nullptr,
            &child_pid,
            nullptr,
            &out_fd,
            &err_fd,
            &err);
        g_strfreev(envp);

        if (!ok) {
            append_console_to_js(std::string("[ERROR] Failed to spawn engine: ") + (err ? err->message : "unknown") + "\n");
            if (err) g_error_free(err);
            return;
        }

        engine_pid = child_pid;
        g_child_engine_pid = child_pid;
        fcntl(out_fd, F_SETFL, fcntl(out_fd, F_GETFL) | O_NONBLOCK);
        engine_io = g_io_channel_unix_new(out_fd);
        g_io_channel_set_encoding(engine_io, nullptr, nullptr);
        g_io_channel_set_buffered(engine_io, FALSE);
        g_io_channel_set_close_on_unref(engine_io, TRUE);
        engine_io_tag = g_io_add_watch(engine_io, (GIOCondition)(G_IO_IN | G_IO_HUP | G_IO_ERR), on_engine_pipe_io, this);

        // moecher's LOG_INFO/LOG_WARN/LOG_ERROR write to stderr — stream err_fd too (never close it, or child gets SIGPIPE/13!)
        if (err_fd >= 0) {
            fcntl(err_fd, F_SETFL, fcntl(err_fd, F_GETFL) | O_NONBLOCK);
            engine_err_io = g_io_channel_unix_new(err_fd);
            g_io_channel_set_encoding(engine_err_io, nullptr, nullptr);
            g_io_channel_set_buffered(engine_err_io, FALSE);
            g_io_channel_set_close_on_unref(engine_err_io, TRUE);
            engine_err_io_tag = g_io_add_watch(engine_err_io, (GIOCondition)(G_IO_IN | G_IO_HUP | G_IO_ERR), on_engine_pipe_io, this);
        }

        engine_watch  = g_child_watch_add(child_pid, on_engine_child_exit, this);
        health_timer  = g_timeout_add(300, on_poll_health, this);
        push_hub_state_to_js();
    }

    static gboolean on_dl_pipe_io(GIOChannel* source, GIOCondition cond, gpointer data) {
        auto* self = static_cast<MoecherLinuxLauncher*>(data);
        guint* slot = (source == self->dl_err_io) ? &self->dl_err_io_tag : &self->dl_io_tag;
        return drain_pipe_channel(source, cond, self, slot, /*normalize_cr=*/true);
    }

    static void on_dl_child_exit(GPid pid, gint status, gpointer data) {
        auto* self = static_cast<MoecherLinuxLauncher*>(data);
        g_spawn_close_pid(pid);
        if (self->dl_pid != pid) return;
        self->dl_pid   = 0;
        self->dl_watch = 0;
        g_child_dl_pid = 0;
        if (self->dl_io) {
            (void)drain_pipe_channel(self->dl_io, G_IO_IN, self, &self->dl_io_tag, true);
        }
        if (self->dl_err_io) {
            (void)drain_pipe_channel(self->dl_err_io, G_IO_IN, self, &self->dl_err_io_tag, true);
        }
        if (self->dl_io_tag) { g_source_remove(self->dl_io_tag); self->dl_io_tag = 0; }
        if (self->dl_io) { g_io_channel_unref(self->dl_io); self->dl_io = nullptr; }
        if (self->dl_err_io_tag) { g_source_remove(self->dl_err_io_tag); self->dl_err_io_tag = 0; }
        if (self->dl_err_io) { g_io_channel_unref(self->dl_err_io); self->dl_err_io = nullptr; }
        if (self->is_quitting) return;

        self->rescan_models();
        bool ok = WIFEXITED(status) && (WEXITSTATUS(status) == 0);
        if (ok) {
            self->append_console_to_js("\n[SUCCESS] Download complete! Click 'Launch Server' above.\n");
        } else {
            self->append_console_to_js("\n[Download exited with " + format_wait_status(status) + "]\n");
        }
        self->push_hub_state_to_js();
    }

    void stop_download() {
        if (dl_io_tag) { g_source_remove(dl_io_tag); dl_io_tag = 0; }
        if (dl_io) { g_io_channel_unref(dl_io); dl_io = nullptr; }
        if (dl_err_io_tag) { g_source_remove(dl_err_io_tag); dl_err_io_tag = 0; }
        if (dl_err_io) { g_io_channel_unref(dl_err_io); dl_err_io = nullptr; }
        if (dl_watch) { g_source_remove(dl_watch); dl_watch = 0; }
        if (dl_pid > 0) {
            pid_t p = dl_pid;
            dl_pid = 0;
            g_child_dl_pid = 0;
            kill(p, SIGTERM);
            int st = 0;
            (void)waitpid(p, &st, 0);
        }
    }

    void start_download(const std::string& model_key) {
        if (dl_pid > 0) return;
        fs::path script = bundled_downloader_path();
        if (!fs::exists(script)) {
            append_console_to_js("[ERROR] Bundled downloader missing at " + script.string() + "\n");
            return;
        }

        eval_js("if(document.getElementById('consolePre')) document.getElementById('consolePre').textContent='';");
        append_console_to_js(">>> Downloading '" + model_key + "' from Hugging Face into " + models_dir.string() + "...\n");

        std::vector<std::string> argv_str = {
            "/usr/bin/env", "PYTHONUNBUFFERED=1", "python3",
            script.string(), "--model", model_key, "--models-root", models_dir.string()
        };
        std::vector<char*> argv_c;
        for (auto& s : argv_str) argv_c.push_back(s.data());
        argv_c.push_back(nullptr);

        gint out_fd = -1, err_fd = -1;
        GPid child_pid = 0;
        GError* err = nullptr;
        gboolean ok = g_spawn_async_with_pipes(
            data_dir.c_str(),
            argv_c.data(),
            nullptr,
            (GSpawnFlags)(G_SPAWN_DO_NOT_REAP_CHILD),
            nullptr, nullptr,
            &child_pid,
            nullptr,
            &out_fd,
            &err_fd,
            &err);
        if (!ok) {
            append_console_to_js(std::string("[ERROR] Could not launch python3 downloader: ") + (err ? err->message : "unknown") + "\n");
            if (err) g_error_free(err);
            return;
        }

        dl_pid = child_pid;
        g_child_dl_pid = child_pid;
        fcntl(out_fd, F_SETFL, fcntl(out_fd, F_GETFL) | O_NONBLOCK);
        dl_io = g_io_channel_unix_new(out_fd);
        g_io_channel_set_encoding(dl_io, nullptr, nullptr);
        g_io_channel_set_buffered(dl_io, FALSE);
        g_io_channel_set_close_on_unref(dl_io, TRUE);
        dl_io_tag = g_io_add_watch(dl_io, (GIOCondition)(G_IO_IN | G_IO_HUP | G_IO_ERR), on_dl_pipe_io, this);

        if (err_fd >= 0) {
            fcntl(err_fd, F_SETFL, fcntl(err_fd, F_GETFL) | O_NONBLOCK);
            dl_err_io = g_io_channel_unix_new(err_fd);
            g_io_channel_set_encoding(dl_err_io, nullptr, nullptr);
            g_io_channel_set_buffered(dl_err_io, FALSE);
            g_io_channel_set_close_on_unref(dl_err_io, TRUE);
            dl_err_io_tag = g_io_add_watch(dl_err_io, (GIOCondition)(G_IO_IN | G_IO_HUP | G_IO_ERR), on_dl_pipe_io, this);
        }

        dl_watch  = g_child_watch_add(child_pid, on_dl_child_exit, this);
        push_hub_state_to_js();
    }

    void open_path_in_desktop(const std::string& path_or_uri) {
        std::string uri = path_or_uri;
        if (uri.rfind("http://", 0) != 0 && uri.rfind("https://", 0) != 0 && uri.rfind("file://", 0) != 0) {
            gchar* u = g_filename_to_uri(path_or_uri.c_str(), nullptr, nullptr);
            if (u) { uri = u; g_free(u); }
        }
        GError* err = nullptr;
        if (!gtk_show_uri_on_window(GTK_WINDOW(window), uri.c_str(), GDK_CURRENT_TIME, &err)) {
            if (err) g_error_free(err);
            std::string cmd = "xdg-open \"" + path_or_uri + "\" >/dev/null 2>&1 &";
            (void)std::system(cmd.c_str());
        }
    }

    void choose_workspace_folder() {
        GtkWidget* dlg = gtk_file_chooser_dialog_new(
            "Choose Agentic Workspace Sandbox Directory",
            GTK_WINDOW(window),
            GTK_FILE_CHOOSER_ACTION_SELECT_FOLDER,
            "Cancel", GTK_RESPONSE_CANCEL,
            "Select Folder", GTK_RESPONSE_ACCEPT,
            nullptr);
        gtk_file_chooser_set_create_folders(GTK_FILE_CHOOSER(dlg), TRUE);
        gtk_file_chooser_set_current_folder(GTK_FILE_CHOOSER(dlg), workspace_dir.c_str());
        if (gtk_dialog_run(GTK_DIALOG(dlg)) == GTK_RESPONSE_ACCEPT) {
            if (char* folder = gtk_file_chooser_get_filename(GTK_FILE_CHOOSER(dlg))) {
                workspace_dir = fs::path(folder);
                g_free(folder);
                save_state();
                push_hub_state_to_js();
            }
        }
        gtk_widget_destroy(dlg);
    }

    void choose_model_folder() {
        GtkWidget* dlg = gtk_file_chooser_dialog_new(
            "Select a Model Folder",
            GTK_WINDOW(window),
            GTK_FILE_CHOOSER_ACTION_SELECT_FOLDER,
            "Cancel", GTK_RESPONSE_CANCEL,
            "Add Model Folder", GTK_RESPONSE_ACCEPT,
            nullptr);
        if (gtk_dialog_run(GTK_DIALOG(dlg)) == GTK_RESPONSE_ACCEPT) {
            if (char* folder = gtk_file_chooser_get_filename(GTK_FILE_CHOOSER(dlg))) {
                std::string chosen(folder);
                g_free(folder);
                if (std::find(extra_model_dirs.begin(), extra_model_dirs.end(), chosen) == extra_model_dirs.end()) {
                    extra_model_dirs.push_back(chosen);
                    save_state();
                }
                rescan_models();
                fs::path direct_mf = fs::path(chosen) / "moecher_manifest.json";
                DiscoveredModelInfo info;
                if (inspect_manifest(direct_mf, info)) {
                    start_engine(info.manifest, info.name);
                } else {
                    show_hub();
                }
            }
        }
        gtk_widget_destroy(dlg);
    }

    void install_cli_symlink() {
        fs::path target = bundled_engine_path();
        const char* home_env = std::getenv("HOME");
        fs::path local_bin = ((home_env && home_env[0]) ? fs::path(home_env) : fs::current_path()) / ".local" / "bin";
        std::error_code ec;
        fs::create_directories(local_bin, ec);
        fs::path link_path = local_bin / "moecher";
        fs::remove(link_path, ec);
        fs::create_symlink(target, link_path, ec);

        GtkWidget* dlg = gtk_message_dialog_new(
            GTK_WINDOW(window),
            GTK_DIALOG_MODAL,
            ec ? GTK_MESSAGE_ERROR : GTK_MESSAGE_INFO,
            GTK_BUTTONS_OK,
            "%s",
            ec ? "Could Not Create CLI Symlink" : "Installed 'moecher' CLI Symlink");
        std::string msg = ec
            ? ec.message()
            : ("Linked:\n" + link_path.string() + " → " + target.string() + "\n\nEnsure ~/.local/bin is in your PATH.");
        gtk_message_dialog_format_secondary_text(GTK_MESSAGE_DIALOG(dlg), "%s", msg.c_str());
        gtk_dialog_run(GTK_DIALOG(dlg));
        gtk_widget_destroy(dlg);
    }

    void handle_js_message(const std::string& json_str) {
        json body;
        try { body = json::parse(json_str); } catch (...) { return; }
        if (!body.is_object()) return;
        std::string action = body.value("action", "");

        if (action == "launch") {
            std::string mf = body.value("manifest", "");
            std::string nm = body.value("name", display_name_for_manifest(mf));
            if (!mf.empty()) start_engine(mf, nm);
        } else if (action == "restartActive") {
            if (!active_manifest.empty()) start_engine(active_manifest, active_model_name);
        } else if (action == "setPerm") {
            std::string field = body.value("field", "");
            bool val = body.value("value", false);
            if (field == "enableTools") {
                enable_tools = val;
                if (!val) {
                    agentic_mode = false;
                    allow_file_write = false;
                    allow_host_exec = false;
                    headless_browsing = false;
                }
            } else if (field == "agenticMode") {
                agentic_mode = val;
                if (val) enable_tools = true;
            } else if (field == "allowFileWrite") {
                if (val) {
                    if (confirm_file_write_modal()) {
                        allow_file_write = true;
                        enable_tools = true;
                    }
                } else {
                    allow_file_write = false;
                }
            } else if (field == "allowHostExec") {
                if (val) {
                    if (confirm_host_exec_modal(false)) {
                        allow_host_exec = true;
                        enable_tools = true;
                    }
                } else {
                    allow_host_exec = false;
                    headless_browsing = false;
                }
            } else if (field == "headlessBrowsing") {
                if (val) {
                    if (allow_host_exec || confirm_host_exec_modal(true)) {
                        headless_browsing = true;
                        allow_host_exec = true;
                        enable_tools = true;
                    }
                } else {
                    headless_browsing = false;
                }
            }
            save_state();
            push_hub_state_to_js();
        } else if (action == "setTuning") {
            if (body.contains("cpuThreads"))   cpu_threads = std::clamp(body.value("cpuThreads", 0), 0, 128);
            if (body.contains("pinPhysCores")) pin_phys_cores = body.value("pinPhysCores", true);
            if (body.contains("ctxSize"))      ctx_size = std::clamp(body.value("ctxSize", 16384), 2048, 131072);
            if (body.contains("thinkBudget"))  think_budget = std::clamp(body.value("thinkBudget", 512), -1, 32768);
            if (body.contains("igpuMode") && body["igpuMode"].is_string()) {
                std::string im = body["igpuMode"].get<std::string>();
                if (im == "off" || im == "auto" || im == "0.20" || im == "0.35" || im == "0.50" || im == "1.00") {
                    igpu_mode = has_intel_igpu ? im : "off";
                }
            }
            save_state();
            push_hub_state_to_js();
        } else if (action == "resetSafeMode") {
            agentic_mode = false;
            enable_tools = false;
            allow_file_write = false;
            allow_host_exec = false;
            headless_browsing = false;
            save_state();
            push_hub_state_to_js();
        } else if (action == "chooseWorkspace") {
            choose_workspace_folder();
        } else if (action == "resetWorkspace") {
            workspace_dir = default_workspace_dir;
            save_state();
            push_hub_state_to_js();
        } else if (action == "openWorkspaceDir") {
            std::error_code ec;
            fs::create_directories(workspace_dir, ec);
            open_path_in_desktop(workspace_dir.string());
        } else if (action == "openChat") {
            load_active_workbench();
        } else if (action == "rescan") {
            rescan_models();
            push_hub_state_to_js();
        } else if (action == "addFolder") {
            choose_model_folder();
        } else if (action == "openModelsDir") {
            open_path_in_desktop(models_dir.string());
        } else if (action == "reveal") {
            std::string p = body.value("path", "");
            if (!p.empty()) open_path_in_desktop(fs::path(p).parent_path().string());
        } else if (action == "setAutoLaunch") {
            auto_launch = body.value("value", false);
            save_state();
        } else if (action == "download") {
            std::string key = body.value("key", "");
            if (!key.empty()) start_download(key);
        } else if (action == "cancelTask") {
            if (dl_pid > 0) {
                stop_download();
                append_console_to_js("\n[Cancelled model download]\n");
            } else if (engine_pid > 0 && !engine_ready) {
                stop_engine();
                append_console_to_js("\n[Stopped model startup]\n");
            }
            push_hub_state_to_js();
        }
    }

    static void on_quick_switch_activate(GtkMenuItem* item, gpointer data) {
        auto* self = static_cast<MoecherLinuxLauncher*>(data);
        const char* mf = static_cast<const char*>(g_object_get_data(G_OBJECT(item), "manifest"));
        if (mf && mf[0]) {
            gtk_widget_show_all(self->window);
            gtk_window_present(GTK_WINDOW(self->window));
            self->start_engine(mf, self->display_name_for_manifest(mf));
        }
    }

    void rebuild_quick_switch_menu() {
        if (!quick_switch_menu) return;
        GList* children = gtk_container_get_children(GTK_CONTAINER(quick_switch_menu));
        for (GList* l = children; l != nullptr; l = l->next) {
            gtk_widget_destroy(GTK_WIDGET(l->data));
        }
        g_list_free(children);

        if (discovered_models.empty()) {
            GtkWidget* empty = gtk_menu_item_new_with_label("No local models yet — open Launcher...");
            g_signal_connect(empty, "activate", G_CALLBACK(+[](GtkMenuItem*, gpointer d) {
                auto* s = static_cast<MoecherLinuxLauncher*>(d);
                gtk_widget_show_all(s->window);
                gtk_window_present(GTK_WINDOW(s->window));
                s->show_hub();
            }), this);
            gtk_menu_shell_append(GTK_MENU_SHELL(quick_switch_menu), empty);
        } else {
            for (const auto& m : discovered_models) {
                char buf[512];
                std::snprintf(buf, sizeof(buf), "%s%s (%.1f GB)",
                              (engine_ready && active_manifest == m.manifest) ? "● " : "",
                              m.name.c_str(), m.size_gb);
                GtkWidget* it = gtk_menu_item_new_with_label(buf);
                g_object_set_data_full(G_OBJECT(it), "manifest", g_strdup(m.manifest.c_str()), g_free);
                g_signal_connect(it, "activate", G_CALLBACK(on_quick_switch_activate), this);
                gtk_menu_shell_append(GTK_MENU_SHELL(quick_switch_menu), it);
            }
        }
        gtk_widget_show_all(quick_switch_menu);
    }

    void quit_app() {
        is_quitting = true;
        stop_download();
        stop_engine();
        gtk_main_quit();
    }
};

static void on_script_message_cb(WebKitUserContentManager*, WebKitJavascriptResult* js_result, gpointer user_data) {
    auto* self = static_cast<MoecherLinuxLauncher*>(user_data);
    JSCValue* val = webkit_javascript_result_get_js_value(js_result);
    if (!val) return;
    gchar* s = nullptr;
    if (jsc_value_is_string(val)) {
        s = jsc_value_to_string(val);
    } else {
        s = jsc_value_to_json(val, 0);
    }
    if (s) {
        self->handle_js_message(s);
        g_free(s);
    }
}

static gboolean on_decide_policy_cb(WebKitWebView*, WebKitPolicyDecision* decision, WebKitPolicyDecisionType type, gpointer user_data) {
    if (type == WEBKIT_POLICY_DECISION_TYPE_NEW_WINDOW_ACTION) {
        auto* self = static_cast<MoecherLinuxLauncher*>(user_data);
        WebKitNavigationAction* nav = webkit_navigation_policy_decision_get_navigation_action(WEBKIT_NAVIGATION_POLICY_DECISION(decision));
        WebKitURIRequest* req = webkit_navigation_action_get_request(nav);
        const char* uri = req ? webkit_uri_request_get_uri(req) : nullptr;
        if (uri && uri[0]) self->open_path_in_desktop(uri);
        webkit_policy_decision_ignore(decision);
        return TRUE;
    }
    return FALSE;
}

static gboolean on_window_delete_event(GtkWidget* widget, GdkEvent*, gpointer user_data) {
    auto* self = static_cast<MoecherLinuxLauncher*>(user_data);
    if (self->has_tray && (self->engine_ready || self->engine_pid > 0)) {
        gtk_widget_hide(widget);
        return TRUE; // Keep server alive in Ubuntu top-bar tray
    }
    if (self->engine_ready || self->engine_pid > 0) {
        GtkWidget* dlg = gtk_message_dialog_new(
            GTK_WINDOW(self->window),
            GTK_DIALOG_MODAL,
            GTK_MESSAGE_QUESTION,
            GTK_BUTTONS_NONE,
            "Model Server Is Currently Running");
        std::string msg = "Active server: " + self->active_model_name +
                          " (http://127.0.0.1:" + std::to_string(self->active_port) + "/v1)\n\n"
                          "Would you like to minimize the window and keep the local API running, or quit and stop the server?";
        gtk_message_dialog_format_secondary_text(GTK_MESSAGE_DIALOG(dlg), "%s", msg.c_str());
        gtk_dialog_add_buttons(GTK_DIALOG(dlg),
                               "Cancel", GTK_RESPONSE_CANCEL,
                               "Minimize (Keep Server Running)", GTK_RESPONSE_NO,
                               "Quit & Stop Server", GTK_RESPONSE_YES,
                               nullptr);
        int resp = gtk_dialog_run(GTK_DIALOG(dlg));
        gtk_widget_destroy(dlg);
        if (resp == GTK_RESPONSE_NO) {
            gtk_window_iconify(GTK_WINDOW(self->window));
            return TRUE;
        }
        if (resp != GTK_RESPONSE_YES) {
            return TRUE;
        }
    }
    self->quit_app();
    return FALSE;
}

static GtkWidget* build_menubar(MoecherLinuxLauncher* app, GtkAccelGroup* accel) {
    GtkWidget* bar = gtk_menu_bar_new();

    auto add_item = [&](GtkWidget* menu, const char* label, guint key, GdkModifierType mods, GCallback cb) {
        GtkWidget* it = gtk_menu_item_new_with_label(label);
        if (key != 0) gtk_widget_add_accelerator(it, "activate", accel, key, mods, GTK_ACCEL_VISIBLE);
        g_signal_connect(it, "activate", cb, app);
        gtk_menu_shell_append(GTK_MENU_SHELL(menu), it);
        return it;
    };

    // 1. MinnieTheMoEcher Menu
    GtkWidget* app_root = gtk_menu_item_new_with_label("MinnieTheMoEcher");
    GtkWidget* app_menu = gtk_menu_new();
    gtk_menu_item_set_submenu(GTK_MENU_ITEM(app_root), app_menu);
    add_item(app_menu, "Launcher, Agentic Permissions & Models...", GDK_KEY_m, GDK_CONTROL_MASK,
             G_CALLBACK(+[](GtkMenuItem*, gpointer d) { static_cast<MoecherLinuxLauncher*>(d)->show_hub(); }));
    add_item(app_menu, "Add Existing Model Folder...", GDK_KEY_o, GDK_CONTROL_MASK,
             G_CALLBACK(+[](GtkMenuItem*, gpointer d) { static_cast<MoecherLinuxLauncher*>(d)->choose_model_folder(); }));
    add_item(app_menu, "Choose Agentic Workspace Folder...", 0, (GdkModifierType)0,
             G_CALLBACK(+[](GtkMenuItem*, gpointer d) { static_cast<MoecherLinuxLauncher*>(d)->choose_workspace_folder(); }));
    add_item(app_menu, "Install 'moecher' CLI to ~/.local/bin...", 0, (GdkModifierType)0,
             G_CALLBACK(+[](GtkMenuItem*, gpointer d) { static_cast<MoecherLinuxLauncher*>(d)->install_cli_symlink(); }));
    gtk_menu_shell_append(GTK_MENU_SHELL(app_menu), gtk_separator_menu_item_new());
    add_item(app_menu, "Quit MinnieTheMoEcher", GDK_KEY_q, GDK_CONTROL_MASK,
             G_CALLBACK(+[](GtkMenuItem*, gpointer d) { static_cast<MoecherLinuxLauncher*>(d)->quit_app(); }));
    gtk_menu_shell_append(GTK_MENU_SHELL(bar), app_root);

    // 2. Server Menu
    GtkWidget* srv_root = gtk_menu_item_new_with_label("Server");
    GtkWidget* srv_menu = gtk_menu_new();
    gtk_menu_item_set_submenu(GTK_MENU_ITEM(srv_root), srv_menu);
    add_item(srv_menu, "Open Active Workbench", GDK_KEY_1, GDK_CONTROL_MASK,
             G_CALLBACK(+[](GtkMenuItem*, gpointer d) {
                 auto* s = static_cast<MoecherLinuxLauncher*>(d);
                 if (s->engine_ready) s->load_active_workbench();
                 else s->show_hub();
             }));
    add_item(srv_menu, "Configure Agentic, CPU & Models...", GDK_KEY_2, GDK_CONTROL_MASK,
             G_CALLBACK(+[](GtkMenuItem*, gpointer d) { static_cast<MoecherLinuxLauncher*>(d)->show_hub(); }));
    add_item(srv_menu, "Open in Default Browser", GDK_KEY_b, GDK_CONTROL_MASK,
             G_CALLBACK(+[](GtkMenuItem*, gpointer d) {
                 auto* s = static_cast<MoecherLinuxLauncher*>(d);
                 if (s->engine_ready) s->open_path_in_desktop("http://127.0.0.1:" + std::to_string(s->active_port) + "/");
                 else s->show_hub();
             }));
    add_item(srv_menu, "Reload Page", GDK_KEY_r, GDK_CONTROL_MASK,
             G_CALLBACK(+[](GtkMenuItem*, gpointer d) {
                 auto* s = static_cast<MoecherLinuxLauncher*>(d);
                 if (s->showing_hub) { s->rescan_models(); s->push_hub_state_to_js(); }
                 else webkit_web_view_reload(s->web_view);
             }));
    gtk_menu_shell_append(GTK_MENU_SHELL(srv_menu), gtk_separator_menu_item_new());
    add_item(srv_menu, "Open Workspace Folder", 0, (GdkModifierType)0,
             G_CALLBACK(+[](GtkMenuItem*, gpointer d) {
                 auto* s = static_cast<MoecherLinuxLauncher*>(d);
                 s->open_path_in_desktop(s->workspace_dir.string());
             }));
    add_item(srv_menu, "Open Models Folder", 0, (GdkModifierType)0,
             G_CALLBACK(+[](GtkMenuItem*, gpointer d) {
                 auto* s = static_cast<MoecherLinuxLauncher*>(d);
                 s->open_path_in_desktop(s->models_dir.string());
             }));
    add_item(srv_menu, "View Engine Log (moecher.log)", GDK_KEY_l, GDK_CONTROL_MASK,
             G_CALLBACK(+[](GtkMenuItem*, gpointer d) {
                 auto* s = static_cast<MoecherLinuxLauncher*>(d);
                 if (!fs::exists(s->log_file_path)) { std::ofstream(s->log_file_path) << ""; }
                 s->open_path_in_desktop(s->log_file_path.string());
             }));
    gtk_menu_shell_append(GTK_MENU_SHELL(srv_menu), gtk_separator_menu_item_new());
    add_item(srv_menu, "Stop Active Model Server", 0, (GdkModifierType)0,
             G_CALLBACK(+[](GtkMenuItem*, gpointer d) {
                 auto* s = static_cast<MoecherLinuxLauncher*>(d);
                 s->stop_engine();
                 s->show_hub();
             }));
    gtk_menu_shell_append(GTK_MENU_SHELL(bar), srv_root);

    return bar;
}

static void build_tray_menu(MoecherLinuxLauncher* app) {
    app->tray_menu = gtk_menu_new();
    app->tray_status_item = gtk_menu_item_new_with_label("○ Server Idle — Select a Model");
    gtk_widget_set_sensitive(app->tray_status_item, FALSE);
    gtk_menu_shell_append(GTK_MENU_SHELL(app->tray_menu), app->tray_status_item);

    app->tray_sec_item = gtk_menu_item_new_with_label(app->security_summary_label().c_str());
    gtk_widget_set_sensitive(app->tray_sec_item, FALSE);
    gtk_menu_shell_append(GTK_MENU_SHELL(app->tray_menu), app->tray_sec_item);
    gtk_menu_shell_append(GTK_MENU_SHELL(app->tray_menu), gtk_separator_menu_item_new());

    auto add_tray = [&](const char* lbl, GCallback cb) {
        GtkWidget* it = gtk_menu_item_new_with_label(lbl);
        g_signal_connect(it, "activate", cb, app);
        gtk_menu_shell_append(GTK_MENU_SHELL(app->tray_menu), it);
    };

    add_tray("Show MinnieTheMoEcher Window", G_CALLBACK(+[](GtkMenuItem*, gpointer d) {
        auto* s = static_cast<MoecherLinuxLauncher*>(d);
        gtk_widget_show_all(s->window);
        gtk_window_present(GTK_WINDOW(s->window));
    }));
    add_tray("Open Web UI in Browser", G_CALLBACK(+[](GtkMenuItem*, gpointer d) {
        auto* s = static_cast<MoecherLinuxLauncher*>(d);
        if (s->engine_ready) s->open_path_in_desktop("http://127.0.0.1:" + std::to_string(s->active_port) + "/");
        else { gtk_widget_show_all(s->window); gtk_window_present(GTK_WINDOW(s->window)); s->show_hub(); }
    }));
    add_tray("Launcher, Agentic Mode & Models...", G_CALLBACK(+[](GtkMenuItem*, gpointer d) {
        auto* s = static_cast<MoecherLinuxLauncher*>(d);
        gtk_widget_show_all(s->window);
        gtk_window_present(GTK_WINDOW(s->window));
        s->show_hub();
    }));

    GtkWidget* switch_root = gtk_menu_item_new_with_label("Quick Switch Local Model");
    app->quick_switch_menu = gtk_menu_new();
    gtk_menu_item_set_submenu(GTK_MENU_ITEM(switch_root), app->quick_switch_menu);
    gtk_menu_shell_append(GTK_MENU_SHELL(app->tray_menu), switch_root);

    gtk_menu_shell_append(GTK_MENU_SHELL(app->tray_menu), gtk_separator_menu_item_new());
    add_tray("Stop Model Server", G_CALLBACK(+[](GtkMenuItem*, gpointer d) {
        auto* s = static_cast<MoecherLinuxLauncher*>(d);
        s->stop_engine();
        s->show_hub();
    }));
    add_tray("Quit MinnieTheMoEcher", G_CALLBACK(+[](GtkMenuItem*, gpointer d) {
        static_cast<MoecherLinuxLauncher*>(d)->quit_app();
    }));

    gtk_widget_show_all(app->tray_menu);
    app->has_tray = app->tray.init(app->icon_file_path.string(), GTK_MENU(app->tray_menu));
}

} // namespace

int main(int argc, char* argv[]) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGTERM, CleanupChildOnSignal);
    signal(SIGINT,  CleanupChildOnSignal);

    g_set_prgname("minnie-the-moecher");
    g_set_application_name("MinnieTheMoEcher");
    gtk_init(&argc, &argv);

    if (GtkSettings* gs = gtk_settings_get_default()) {
        g_object_set(gs, "gtk-application-prefer-dark-theme", TRUE, nullptr);
    }

    MoecherLinuxLauncher app;
    app.init_paths_and_hardware();

    app.window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(app.window), "MinnieTheMoEcher — Linux AI Runtime & Model Hub");
    gtk_window_set_default_size(GTK_WINDOW(app.window), 1360, 880);
    gtk_widget_set_size_request(app.window, 920, 660);
    gtk_window_set_position(GTK_WINDOW(app.window), GTK_WIN_POS_CENTER);
    if (!app.icon_file_path.empty() && fs::exists(app.icon_file_path)) {
        gtk_window_set_icon_from_file(GTK_WINDOW(app.window), app.icon_file_path.c_str(), nullptr);
    }
    g_signal_connect(app.window, "delete-event", G_CALLBACK(on_window_delete_event), &app);

    GtkAccelGroup* accel = gtk_accel_group_new();
    gtk_window_add_accel_group(GTK_WINDOW(app.window), accel);

    GtkWidget* vbox = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    gtk_container_add(GTK_CONTAINER(app.window), vbox);

    GtkWidget* menubar = build_menubar(&app, accel);
    gtk_box_pack_start(GTK_BOX(vbox), menubar, FALSE, FALSE, 0);

    WebKitUserContentManager* ucm = webkit_user_content_manager_new();
    g_signal_connect(ucm, "script-message-received::moecherHost", G_CALLBACK(on_script_message_cb), &app);
    webkit_user_content_manager_register_script_message_handler(ucm, "moecherHost");

    app.web_view = WEBKIT_WEB_VIEW(webkit_web_view_new_with_user_content_manager(ucm));
    WebKitSettings* ws = webkit_web_view_get_settings(app.web_view);
    webkit_settings_set_enable_javascript(ws, TRUE);
    webkit_settings_set_allow_file_access_from_file_urls(ws, TRUE);
    GdkRGBA dark_bg{0.055, 0.063, 0.090, 1.0};
    webkit_web_view_set_background_color(app.web_view, &dark_bg);
    g_signal_connect(app.web_view, "decide-policy", G_CALLBACK(on_decide_policy_cb), &app);

    gtk_box_pack_start(GTK_BOX(vbox), GTK_WIDGET(app.web_view), TRUE, TRUE, 0);

    build_tray_menu(&app);
    app.rescan_models();
    app.update_security_indicators();
    app.show_hub();

    gtk_widget_show_all(app.window);

    if (app.auto_launch && !app.active_manifest.empty() && fs::exists(app.active_manifest)) {
        app.start_engine(app.active_manifest, app.display_name_for_manifest(app.active_manifest));
    }

    gtk_main();
    return 0;
}
