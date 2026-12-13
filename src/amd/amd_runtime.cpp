#include "amd_runtime.hpp"
#include "amd_hip_device_headers.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <unordered_map>

#if defined(_WIN32) || defined(_WIN64)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dxgi.h>
#else
#include <dlfcn.h>
#endif

namespace moecher_amd {
namespace {

// ── Dynamic Library Helpers ────────────────────────────────────────────────────

static void* load_shared_lib(const char* name) {
#if defined(_WIN32) || defined(_WIN64)
    return reinterpret_cast<void*>(LoadLibraryA(name));
#else
    return dlopen(name, RTLD_NOW | RTLD_LOCAL);
#endif
}

static void* get_lib_sym(void* lib, const char* sym) {
    if (!lib) return nullptr;
#if defined(_WIN32) || defined(_WIN64)
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), sym));
#else
    return dlsym(lib, sym);
#endif
}

// ── HIP Runtime Function Pointer Table ─────────────────────────────────────────

struct HipApi {
    void* lib = nullptr;

    int (*hipInit)(unsigned int) = nullptr;
    int (*hipGetDeviceCount)(int*) = nullptr;
    int (*hipGetDevice)(int*) = nullptr;
    int (*hipSetDevice)(int) = nullptr;
    int (*hipSetDeviceFlags)(unsigned int) = nullptr;
    int (*hipDeviceGetName)(char*, int, int) = nullptr;
    int (*hipDeviceTotalMem)(size_t*, int) = nullptr;
    int (*hipDeviceGetAttribute)(int*, int, int) = nullptr;
    int (*hipGetDevicePropertiesR0600)(void*, int) = nullptr;
    int (*hipMemGetInfo)(size_t*, size_t*) = nullptr;
    int (*hipDeviceSynchronize)(void) = nullptr;
    int (*hipDeviceCanAccessPeer)(int*, int, int) = nullptr;
    int (*hipDeviceEnablePeerAccess)(int, unsigned int) = nullptr;

    int (*hipMalloc)(void**, size_t) = nullptr;
    int (*hipFree)(void*) = nullptr;
    int (*hipHostMalloc)(void**, size_t, unsigned int) = nullptr;
    int (*hipHostFree)(void*) = nullptr;
    int (*hipMallocManaged)(void**, size_t, unsigned int) = nullptr;
    int (*hipHostRegister)(void*, size_t, unsigned int) = nullptr;
    int (*hipHostUnregister)(void*) = nullptr;
    int (*hipHostGetDevicePointer)(void**, void*, unsigned int) = nullptr;

    int (*hipMemcpy)(void*, const void*, size_t, int) = nullptr;
    int (*hipMemcpyAsync)(void*, const void*, size_t, int, void*) = nullptr;
    int (*hipMemcpyPeerAsync)(void*, int, const void*, int, size_t, void*) = nullptr;
    int (*hipMemset)(void*, int, size_t) = nullptr;
    int (*hipMemsetAsync)(void*, int, size_t, void*) = nullptr;

    int (*hipStreamCreate)(void**) = nullptr;
    int (*hipStreamCreateWithFlags)(void**, unsigned int) = nullptr;
    int (*hipStreamDestroy)(void*) = nullptr;
    int (*hipStreamSynchronize)(void*) = nullptr;
    int (*hipStreamQuery)(void*) = nullptr;
    int (*hipStreamWaitEvent)(void*, void*, unsigned int) = nullptr;

    int (*hipEventCreate)(void**) = nullptr;
    int (*hipEventCreateWithFlags)(void**, unsigned int) = nullptr;
    int (*hipEventDestroy)(void*) = nullptr;
    int (*hipEventRecord)(void*, void*) = nullptr;
    int (*hipEventSynchronize)(void*) = nullptr;
    int (*hipEventQuery)(void*) = nullptr;
    int (*hipEventElapsedTime)(float*, void*, void*) = nullptr;

    int (*hipStreamBeginCapture)(void*, int) = nullptr;
    int (*hipStreamEndCapture)(void*, void**) = nullptr;
    int (*hipStreamIsCapturing)(void*, int*) = nullptr;
    int (*hipGraphInstantiate)(void**, void*, void**, char*, size_t) = nullptr;
    int (*hipGraphLaunch)(void*, void*) = nullptr;
    int (*hipGraphDestroy)(void*) = nullptr;
    int (*hipGraphExecDestroy)(void*) = nullptr;

    int (*hipModuleLoadData)(void**, const void*) = nullptr;
    int (*hipModuleUnload)(void*) = nullptr;
    int (*hipModuleGetFunction)(void**, void*, const char*) = nullptr;
    int (*hipModuleLaunchKernel)(void*, unsigned int, unsigned int, unsigned int,
                                 unsigned int, unsigned int, unsigned int,
                                 unsigned int, void*, void**, void**) = nullptr;
    int (*hipFuncSetAttribute)(const void*, int, int) = nullptr;

    int (*hipGetLastError)(void) = nullptr;
    int (*hipPeekAtLastError)(void) = nullptr;
    const char* (*hipGetErrorString)(int) = nullptr;
};

// ── AMD Comgr Function Pointer Table ───────────────────────────────────────────

struct ComgrApi {
    void* lib = nullptr;

    int (*get_version)(size_t*, size_t*) = nullptr;
    int (*status_string)(int, const char**) = nullptr;
    int (*get_isa_count)(size_t*) = nullptr;
    int (*get_isa_name)(size_t, const char**) = nullptr;
    int (*create_data_set)(uint64_t*) = nullptr;
    int (*destroy_data_set)(uint64_t) = nullptr;
    int (*create_data)(int, uint64_t*) = nullptr;
    int (*release_data)(uint64_t) = nullptr;
    int (*set_data)(uint64_t, size_t, const char*) = nullptr;
    int (*set_data_name)(uint64_t, const char*) = nullptr;
    int (*get_data)(uint64_t, size_t*, char*) = nullptr;
    int (*data_set_add)(uint64_t, uint64_t) = nullptr;
    int (*create_action_info)(uint64_t*) = nullptr;
    int (*destroy_action_info)(uint64_t) = nullptr;
    int (*action_info_set_language)(uint64_t, int) = nullptr;
    int (*action_info_set_isa_name)(uint64_t, const char*) = nullptr;
    int (*action_info_set_device_lib_linking)(uint64_t, bool) = nullptr;
    int (*action_info_set_logging)(uint64_t, bool) = nullptr;
    int (*action_info_set_option_list)(uint64_t, const char*[], size_t) = nullptr;
    int (*do_action)(int, uint64_t, uint64_t, uint64_t) = nullptr;
    int (*action_data_count)(uint64_t, int, size_t*) = nullptr;
    int (*action_data_get_data)(uint64_t, int, size_t, uint64_t*) = nullptr;
    int (*demangle_symbol_name)(uint64_t, uint64_t*) = nullptr;
};

static HipApi   g_hip;
static ComgrApi g_comgr;
static std::once_flag g_init_once;
static bool g_runtime_ok = false;

static std::string g_gpu_name = "AMD Radeon GPU";
static std::string g_gcn_arch = "gfx1201";
static std::string g_comgr_isa = "amdgcn-amd-amdhsa--gfx1201";
static size_t g_total_vram = 0;
static size_t g_max_lds_per_block = 65536;
static int g_num_cus = 64;
static int g_l2_bytes = 64 * 1024 * 1024;
static int g_warp_size = 32;
static int g_comgr_lang_hip = 3; // Comgr 3.x = 3, Comgr 2.x = 4

// 256-slot x 64 KB (16 MB) event-fenced pinned host staging ring matching CUDA's <=64 KB inline H2D staging guarantee
static constexpr size_t kH2DStageSlotBytes = 65536;
static constexpr uint32_t kH2DStageGroupSlots = 32;
static constexpr uint32_t kH2DStageGroups = 8;
static constexpr uint32_t kH2DStageSlots = kH2DStageGroupSlots * kH2DStageGroups; // 256
static uint8_t* g_h2d_stage_ring = nullptr;
static std::mutex g_h2d_ring_mtx;
static uint32_t g_h2d_stage_idx = 0;
static void* g_h2d_group_events[kH2DStageGroups][4] = {};
static int g_h2d_group_n_events[kH2DStageGroups] = {};
static cudaStream_t g_h2d_group_cur_stream[kH2DStageGroups] = {};
static bool g_h2d_group_has_stream[kH2DStageGroups] = {};

static cudaError_t map_hip_err(int hip_err) {
    if (hip_err == 0) return cudaSuccess;
    if (hip_err == 2) return cudaErrorMemoryAllocation;
    if (hip_err == 600) return cudaErrorNotReady;
    if (hip_err == 704) return cudaErrorPeerAccessAlreadyEnabled;
    if (hip_err == 801 || hip_err == 900) return cudaErrorNotSupported;
    return static_cast<cudaError_t>(hip_err);
}

static std::string demangle_symbol(const std::string& mangled) {
    if (!g_comgr.lib || !g_comgr.demangle_symbol_name) return mangled;
    uint64_t d_in = 0, d_out = 0;
    if (g_comgr.create_data(9 /*BYTES*/, &d_in) != 0) return mangled;
    g_comgr.set_data(d_in, mangled.size(), mangled.data());
    std::string res = mangled;
    if (g_comgr.demangle_symbol_name(d_in, &d_out) == 0) {
        size_t sz = 0;
        if (g_comgr.get_data(d_out, &sz, nullptr) == 0 && sz > 0) {
            std::string buf(sz, '\0');
            if (g_comgr.get_data(d_out, &sz, buf.data()) == 0) {
                while (!buf.empty() && buf.back() == '\0') buf.pop_back();
                if (!buf.empty()) res = std::move(buf);
            }
        }
        g_comgr.release_data(d_out);
    }
    g_comgr.release_data(d_in);
    return res;
}

// Normalize a C++ template/function identifier so Clang Itanium demangled names and MSVC __FUNCSIG__
// produce identical canonical keys (e.g. "gemv_int4_kernel<__nv_bfloat16,false,4>").
static std::string normalize_template_arg(std::string arg) {
    // Strip leading/trailing spaces
    auto trim = [](std::string& s) {
        size_t a = 0;
        while (a < s.size() && std::isspace((unsigned char)s[a])) ++a;
        size_t b = s.size();
        while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
        s = s.substr(a, b - a);
    };
    trim(arg);
    // Strip "struct ", "class ", "enum " prefixes
    for (const char* kw : {"struct ", "class ", "enum "}) {
        size_t klen = std::strlen(kw);
        size_t pos = 0;
        while ((pos = arg.find(kw, pos)) != std::string::npos) {
            if (pos == 0 || !std::isalnum((unsigned char)arg[pos - 1])) {
                arg.erase(pos, klen);
            } else {
                pos += klen;
            }
        }
    }
    trim(arg);
    // Strip cast prefix like "(Qwen4GgmlType)20" or "(int)4"
    if (!arg.empty() && arg[0] == '(') {
        size_t close = arg.find(')');
        if (close != std::string::npos && close + 1 < arg.size()) {
            std::string rest = arg.substr(close + 1);
            trim(rest);
            arg = rest;
        }
    }
    // Convert integer literals (including 0x... hex from MSVC __FUNCSIG__ or trailing u/l/ll) to canonical decimal
    if (!arg.empty() && (std::isdigit((unsigned char)arg[0]) ||
                         ((arg[0] == '-' || arg[0] == '+') && arg.size() > 1 && std::isdigit((unsigned char)arg[1])))) {
        char* endp = nullptr;
        long long val = std::strtoll(arg.c_str(), &endp, 0);
        if (endp && endp != arg.c_str()) {
            while (*endp == 'u' || *endp == 'U' || *endp == 'l' || *endp == 'L') ++endp;
            if (*endp == '\0') {
                return std::to_string(val);
            }
        }
    }
    // Collapse whitespace
    std::string compact;
    compact.reserve(arg.size());
    for (char c : arg) {
        if (!std::isspace((unsigned char)c)) compact.push_back(c);
    }
    return compact;
}

static std::string canonicalize_kernel_id(const std::string& raw_name_and_tpl) {
    size_t lt = raw_name_and_tpl.find('<');
    if (lt == std::string::npos) {
        std::string base;
        for (char c : raw_name_and_tpl) if (!std::isspace((unsigned char)c)) base.push_back(c);
        // Strip namespace prefix if any
        size_t col = base.rfind("::");
        if (col != std::string::npos) base = base.substr(col + 2);
        return base;
    }
    std::string base = raw_name_and_tpl.substr(0, lt);
    {
        std::string b2;
        for (char c : base) if (!std::isspace((unsigned char)c)) b2.push_back(c);
        size_t col = b2.rfind("::");
        if (col != std::string::npos) b2 = b2.substr(col + 2);
        base = b2;
    }
    size_t gt = raw_name_and_tpl.rfind('>');
    if (gt == std::string::npos || gt <= lt) return base;
    std::string inside = raw_name_and_tpl.substr(lt + 1, gt - lt - 1);

    // Split top-level comma-separated template arguments
    std::vector<std::string> parts;
    int depth = 0;
    size_t start = 0;
    for (size_t i = 0; i < inside.size(); ++i) {
        if (inside[i] == '<' || inside[i] == '(') ++depth;
        else if (inside[i] == '>' || inside[i] == ')') --depth;
        else if (inside[i] == ',' && depth == 0) {
            parts.push_back(normalize_template_arg(inside.substr(start, i - start)));
            start = i + 1;
        }
    }
    parts.push_back(normalize_template_arg(inside.substr(start)));

    std::string out = base + "<";
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += parts[i];
    }
    out.push_back('>');
    return out;
}

// Extract kernel name (+ optional <...> template args) from demangled Itanium symbol:
// e.g. "void layernorm_affine_bf16_kernel<256>(__nv_bfloat16*, ...)" -> "layernorm_affine_bf16_kernel<256>"
static std::string canonical_from_demangled(const std::string& dem) {
    // Find the parameter list '(' at top-level angle-bracket depth 0
    int angle = 0;
    size_t paren = std::string::npos;
    for (size_t i = 0; i < dem.size(); ++i) {
        if (dem[i] == '<') ++angle;
        else if (dem[i] == '>') --angle;
        else if (dem[i] == '(' && angle == 0) {
            paren = i;
            break;
        }
    }
    std::string head = (paren == std::string::npos) ? dem : dem.substr(0, paren);
    // Strip return type ("void ") before function name
    angle = 0;
    size_t name_start = 0;
    for (size_t i = 0; i < head.size(); ++i) {
        if (head[i] == '<') ++angle;
        else if (head[i] == '>') --angle;
        else if (std::isspace((unsigned char)head[i]) && angle == 0) {
            name_start = i + 1;
        }
    }
    return canonicalize_kernel_id(head.substr(name_start));
}

// Extract kernel name (+ optional <...> template args) from host stub __FUNCSIG__ / __PRETTY_FUNCTION__:
// MSVC example: "void __cdecl gemv_int4_kernel<struct __nv_bfloat16,false>(...)"
// GCC/Clang:    "void gemv_int4_kernel(TOut*, ...) [with TOut = __nv_bfloat16; bool ACCUM = false]"
static std::string canonical_from_funcsig(const char* func_sig) {
    std::string s(func_sig ? func_sig : "");
    // Handle GCC/Clang "[with T = ...; U = ...]" suffix if present and no '<' before '('
    size_t with_pos = s.find("[with ");
    size_t paren_pos = s.find('(');
    if (with_pos != std::string::npos && (paren_pos == std::string::npos || s.substr(0, paren_pos).find('<') == std::string::npos)) {
        std::string base = canonical_from_demangled(s.substr(0, with_pos));
        size_t end_br = s.rfind(']');
        if (end_br != std::string::npos && end_br > with_pos + 6) {
            std::string body = s.substr(with_pos + 6, end_br - (with_pos + 6));
            std::vector<std::string> vals;
            size_t start = 0;
            while (start < body.size()) {
                size_t semi = body.find(';', start);
                if (semi == std::string::npos) semi = body.find(',', start);
                std::string item = (semi == std::string::npos) ? body.substr(start) : body.substr(start, semi - start);
                size_t eq = item.find('=');
                if (eq != std::string::npos) vals.push_back(normalize_template_arg(item.substr(eq + 1)));
                if (semi == std::string::npos) break;
                start = semi + 1;
            }
            if (!vals.empty()) {
                std::string out = base + "<";
                for (size_t i = 0; i < vals.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    out += vals[i];
                }
                out.push_back('>');
                return out;
            }
        }
        return base;
    }
    return canonical_from_demangled(s);
}

static void init_runtime_impl() {
    const char* hip_candidates[] = {
#if defined(_WIN32) || defined(_WIN64)
        "amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"
#else
        "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"
#endif
    };
    for (const char* c : hip_candidates) {
        g_hip.lib = load_shared_lib(c);
        if (g_hip.lib) break;
    }
    if (!g_hip.lib) {
        std::fprintf(stderr, "[ERROR] [AMD Backend] Failed to load AMD HIP runtime DLL (amdhip64_7.dll / amdhip64_6.dll).\n");
        return;
    }

#define LOAD_HIP(fn) g_hip.fn = reinterpret_cast<decltype(g_hip.fn)>(get_lib_sym(g_hip.lib, #fn))
    LOAD_HIP(hipInit);
    LOAD_HIP(hipGetDeviceCount);
    LOAD_HIP(hipGetDevice);
    LOAD_HIP(hipSetDevice);
    LOAD_HIP(hipSetDeviceFlags);
    LOAD_HIP(hipDeviceGetName);
    LOAD_HIP(hipDeviceTotalMem);
    LOAD_HIP(hipDeviceGetAttribute);
    LOAD_HIP(hipGetDevicePropertiesR0600);
    LOAD_HIP(hipMemGetInfo);
    LOAD_HIP(hipDeviceSynchronize);
    LOAD_HIP(hipDeviceCanAccessPeer);
    LOAD_HIP(hipDeviceEnablePeerAccess);
    LOAD_HIP(hipMalloc);
    LOAD_HIP(hipFree);
    LOAD_HIP(hipHostMalloc);
    LOAD_HIP(hipHostFree);
    LOAD_HIP(hipMallocManaged);
    LOAD_HIP(hipHostRegister);
    LOAD_HIP(hipHostUnregister);
    LOAD_HIP(hipHostGetDevicePointer);
    LOAD_HIP(hipMemcpy);
    LOAD_HIP(hipMemcpyAsync);
    LOAD_HIP(hipMemcpyPeerAsync);
    LOAD_HIP(hipMemset);
    LOAD_HIP(hipMemsetAsync);
    LOAD_HIP(hipStreamCreate);
    LOAD_HIP(hipStreamCreateWithFlags);
    LOAD_HIP(hipStreamDestroy);
    LOAD_HIP(hipStreamSynchronize);
    LOAD_HIP(hipStreamQuery);
    LOAD_HIP(hipStreamWaitEvent);
    LOAD_HIP(hipEventCreate);
    LOAD_HIP(hipEventCreateWithFlags);
    LOAD_HIP(hipEventDestroy);
    LOAD_HIP(hipEventRecord);
    LOAD_HIP(hipEventSynchronize);
    LOAD_HIP(hipEventQuery);
    LOAD_HIP(hipEventElapsedTime);
    LOAD_HIP(hipStreamBeginCapture);
    LOAD_HIP(hipStreamEndCapture);
    LOAD_HIP(hipStreamIsCapturing);
    LOAD_HIP(hipGraphInstantiate);
    LOAD_HIP(hipGraphLaunch);
    LOAD_HIP(hipGraphDestroy);
    LOAD_HIP(hipGraphExecDestroy);
    LOAD_HIP(hipModuleLoadData);
    LOAD_HIP(hipModuleUnload);
    LOAD_HIP(hipModuleGetFunction);
    LOAD_HIP(hipModuleLaunchKernel);
    LOAD_HIP(hipFuncSetAttribute);
    LOAD_HIP(hipGetLastError);
    LOAD_HIP(hipPeekAtLastError);
    LOAD_HIP(hipGetErrorString);
#undef LOAD_HIP

    if (g_hip.hipInit) g_hip.hipInit(0);
    if (g_hip.hipHostMalloc) {
        void* ring_ptr = nullptr;
        if (g_hip.hipHostMalloc(&ring_ptr, kH2DStageSlotBytes * kH2DStageSlots, 0) == 0 && ring_ptr) {
            g_h2d_stage_ring = static_cast<uint8_t*>(ring_ptr);
            if (g_hip.hipEventCreateWithFlags) {
                for (uint32_t g = 0; g < kH2DStageGroups; ++g) {
                    for (int k = 0; k < 4; ++k) {
                        g_hip.hipEventCreateWithFlags(&g_h2d_group_events[g][k], 0x02u /*hipEventDisableTiming*/);
                    }
                }
            }
        }
    }

    // Query device 0 metadata
    int count = 0;
    if (g_hip.hipGetDeviceCount && g_hip.hipGetDeviceCount(&count) == 0 && count > 0) {
        char name_buf[256] = {0};
        if (g_hip.hipDeviceGetName && g_hip.hipDeviceGetName(name_buf, 255, 0) == 0 && name_buf[0]) {
            g_gpu_name = name_buf;
        }
        size_t free_b = 0, total_b = 0;
        if (g_hip.hipMemGetInfo && g_hip.hipMemGetInfo(&free_b, &total_b) == 0) {
            g_total_vram = total_b;
        } else if (g_hip.hipDeviceTotalMem) {
            g_hip.hipDeviceTotalMem(&g_total_vram, 0);
        }
        // Extract gcnArchName ("gfx1201", "gfx1100", etc.) from hipDeviceProp_tR0600
        if (g_hip.hipGetDevicePropertiesR0600) {
            std::vector<char> raw_prop(4096, 0);
            if (g_hip.hipGetDevicePropertiesR0600(raw_prop.data(), 0) == 0) {
                for (size_t i = 0; i + 7 < raw_prop.size(); ++i) {
                    if (raw_prop[i] == 'g' && raw_prop[i + 1] == 'f' && raw_prop[i + 2] == 'x' &&
                        std::isdigit((unsigned char)raw_prop[i + 3])) {
                        std::string arch;
                        for (size_t j = i; j < raw_prop.size() && raw_prop[j] != '\0' && raw_prop[j] != ':' && j - i < 32; ++j) {
                            arch.push_back(raw_prop[j]);
                        }
                        if (arch.size() >= 6) {
                            g_gcn_arch = arch;
                            break;
                        }
                    }
                }
            }
        }
        if (g_hip.hipDeviceGetAttribute) {
            int v = 0;
            // In HIP 6/7: attr 74 = MaxSharedMemoryPerBlock, attr 63 = MultiprocessorCount, attr 87 = WarpSize, attr 19 = L2CacheSize
            if (g_hip.hipDeviceGetAttribute(&v, 74, 0) == 0 && v >= 32768) g_max_lds_per_block = static_cast<size_t>(v);
            if (g_hip.hipDeviceGetAttribute(&v, 63, 0) == 0 && v > 0) g_num_cus = v;
            if (g_hip.hipDeviceGetAttribute(&v, 87, 0) == 0 && (v == 32 || v == 64)) g_warp_size = v;
            if (g_hip.hipDeviceGetAttribute(&v, 19, 0) == 0 && v > 0) g_l2_bytes = v;
        }
    }

    // Load AMD Comgr for runtime/cached HSACO compilation
    const char* comgr_candidates[] = {
#if defined(_WIN32) || defined(_WIN64)
        "amd_comgr_3.dll", "amd_comgr_2.dll", "amd_comgr.dll"
#else
        "libamd_comgr.so.3", "libamd_comgr.so.2", "libamd_comgr.so"
#endif
    };
    for (const char* c : comgr_candidates) {
        g_comgr.lib = load_shared_lib(c);
        if (g_comgr.lib) break;
    }
    if (g_comgr.lib) {
#define LOAD_COMGR(fn) g_comgr.fn = reinterpret_cast<decltype(g_comgr.fn)>(get_lib_sym(g_comgr.lib, "amd_comgr_" #fn))
        LOAD_COMGR(get_version);
        LOAD_COMGR(status_string);
        LOAD_COMGR(get_isa_count);
        LOAD_COMGR(get_isa_name);
        LOAD_COMGR(create_data_set);
        LOAD_COMGR(destroy_data_set);
        LOAD_COMGR(create_data);
        LOAD_COMGR(release_data);
        LOAD_COMGR(set_data);
        LOAD_COMGR(set_data_name);
        LOAD_COMGR(get_data);
        LOAD_COMGR(data_set_add);
        LOAD_COMGR(create_action_info);
        LOAD_COMGR(destroy_action_info);
        LOAD_COMGR(action_info_set_language);
        LOAD_COMGR(action_info_set_isa_name);
        LOAD_COMGR(action_info_set_device_lib_linking);
        LOAD_COMGR(action_info_set_logging);
        LOAD_COMGR(action_info_set_option_list);
        LOAD_COMGR(do_action);
        LOAD_COMGR(action_data_count);
        LOAD_COMGR(action_data_get_data);
        LOAD_COMGR(demangle_symbol_name);
#undef LOAD_COMGR

        size_t cmaj = 3, cmin = 0;
        if (g_comgr.get_version) g_comgr.get_version(&cmaj, &cmin);
        g_comgr_lang_hip = (cmaj >= 3) ? 3 : 4;

        // Match exact ISA supported by Comgr
        std::string desired = "amdgcn-amd-amdhsa--" + g_gcn_arch;
        bool exact_found = false;
        size_t isa_cnt = 0;
        if (g_comgr.get_isa_count && g_comgr.get_isa_count(&isa_cnt) == 0) {
            for (size_t i = 0; i < isa_cnt; ++i) {
                const char* iname = nullptr;
                if (g_comgr.get_isa_name(i, &iname) == 0 && iname && desired == iname) {
                    exact_found = true;
                    break;
                }
            }
            if (!exact_found) {
                std::string gen = (g_gcn_arch.rfind("gfx12", 0) == 0) ? "amdgcn-amd-amdhsa--gfx12-generic" :
                                  (g_gcn_arch.rfind("gfx11", 0) == 0) ? "amdgcn-amd-amdhsa--gfx11-generic" : desired;
                for (size_t i = 0; i < isa_cnt; ++i) {
                    const char* iname = nullptr;
                    if (g_comgr.get_isa_name(i, &iname) == 0 && iname && gen == iname) {
                        desired = gen;
                        break;
                    }
                }
            }
        }
        g_comgr_isa = desired;
    }

    g_runtime_ok = true;
}

// ── ELF64 .dynsym Parser & HSACO Module Manager ────────────────────────────────

struct Elf64_Ehdr {
    unsigned char e_ident[16];
    uint16_t e_type, e_machine;
    uint32_t e_version;
    uint64_t e_entry, e_phoff, e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx;
};

struct Elf64_Shdr {
    uint32_t sh_name, sh_type;
    uint64_t sh_flags, sh_addr, sh_offset, sh_size;
    uint32_t sh_link, sh_info;
    uint64_t sh_addralign, sh_entsize;
};

struct Elf64_Sym {
    uint32_t st_name;
    unsigned char st_info, st_other;
    uint16_t st_shndx;
    uint64_t st_value, st_size;
};

struct RegisteredModule {
    std::mutex mtx;
    bool registered = false;
    bool compiled = false;
    std::string tag;
    std::string main_filename;
    std::string main_source;
    std::vector<VirtualFile> extra_includes;
    void* hip_module = nullptr;
    // canonical_key -> mangled_elf_symbol
    std::unordered_map<std::string, std::string> canonical_to_mangled;
    // c_name -> hipFunction_t
    std::unordered_map<std::string, void*> func_cache;
    // hipFunction_t -> human-readable name
    std::unordered_map<void*, std::string> ptr_to_name;
};

static RegisteredModule* get_modules() {
    static RegisteredModule s_modules[MOD_COUNT];
    return s_modules;
}

static uint64_t fnv1a_update(uint64_t h, const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void index_elf_symbols(const std::vector<char>& hsaco, std::unordered_map<std::string, std::string>& out_map) {
    if (hsaco.size() < sizeof(Elf64_Ehdr)) return;
    const auto* eh = reinterpret_cast<const Elf64_Ehdr*>(hsaco.data());
    if (eh->e_ident[0] != 0x7f || eh->e_ident[1] != 'E' || eh->e_ident[2] != 'L' || eh->e_ident[3] != 'F') return;
    if (eh->e_shoff == 0 || eh->e_shoff + (size_t)eh->e_shnum * sizeof(Elf64_Shdr) > hsaco.size()) return;

    const auto* shdrs = reinterpret_cast<const Elf64_Shdr*>(hsaco.data() + eh->e_shoff);
    for (uint16_t s = 0; s < eh->e_shnum; ++s) {
        // SHT_SYMTAB = 2, SHT_DYNSYM = 11
        if (shdrs[s].sh_type != 11 && shdrs[s].sh_type != 2) continue;
        if (shdrs[s].sh_link >= eh->e_shnum) continue;
        const auto& str_sh = shdrs[shdrs[s].sh_link];
        if (shdrs[s].sh_offset + shdrs[s].sh_size > hsaco.size()) continue;
        if (str_sh.sh_offset + str_sh.sh_size > hsaco.size()) continue;

        const char* strtab = hsaco.data() + str_sh.sh_offset;
        size_t n_syms = shdrs[s].sh_size / sizeof(Elf64_Sym);
        const auto* syms = reinterpret_cast<const Elf64_Sym*>(hsaco.data() + shdrs[s].sh_offset);

        for (size_t i = 0; i < n_syms; ++i) {
            unsigned char st_type = syms[i].st_info & 0x0fu;
            // STT_FUNC = 2, STT_AMDGPU_HSA_KERNEL = 10
            if (st_type != 10 && st_type != 2) continue;
            if (syms[i].st_shndx == 0 || syms[i].st_name >= str_sh.sh_size) continue;
            std::string sym_name(strtab + syms[i].st_name);
            if (sym_name.empty()) continue;
            // Skip .kd kernel descriptor symbols
            if (sym_name.size() > 3 && sym_name.compare(sym_name.size() - 3, 3, ".kd") == 0) continue;

            out_map[sym_name] = sym_name; // exact C name
            if (sym_name.rfind("_Z", 0) == 0) {
                std::string dem = demangle_symbol(sym_name);
                std::string canon = canonical_from_demangled(dem);
                if (!canon.empty()) {
                    out_map[canon] = sym_name;
                }
            }
        }
    }
}

static bool compile_comgr_hsaco(const RegisteredModule& m, std::vector<char>& out_hsaco) {
    if (!g_comgr.lib || !g_comgr.do_action) {
        std::fprintf(stderr, "[ERROR] [AMD Backend] amd_comgr DLL not available to compile module '%s'.\n", m.tag.c_str());
        return false;
    }

    auto add_vfile = [](uint64_t dset, int kind, const char* name, const char* data, size_t len) {
        uint64_t d = 0;
        g_comgr.create_data(kind, &d);
        g_comgr.set_data(d, len, data);
        g_comgr.set_data_name(d, name);
        g_comgr.data_set_add(dset, d);
        g_comgr.release_data(d);
    };

    uint64_t in_set = 0, reloc_set = 0, exec_set = 0, info = 0, link_info = 0;
    g_comgr.create_data_set(&in_set);
    g_comgr.create_data_set(&reloc_set);
    g_comgr.create_data_set(&exec_set);

    const std::pair<const char*, const char*> std_headers[] = {
        {"cuda_runtime.h", kHipDevCudaRuntimeH},
        {"cuda_runtime_api.h", kHipDevCudaRuntimeH},
        {"cuda_fp16.h", kHipDevCudaFp16H},
        {"cuda_bf16.h", kHipDevCudaBf16H},
        {"cuda_bf16.hpp", kHipDevCudaBf16H},
        {"cuda_fp8.h", kHipDevCudaFp8H},
        {"cublas_v2.h", kHipDevCublasStubH},
        {"cublasLt.h", kHipDevCublasStubH},
        {"cstdint", kHipDevStdH}, {"stdint.h", kHipDevStdH},
        {"cstddef", kHipDevStdH}, {"stddef.h", kHipDevStdH},
        {"cmath", kHipDevStdH}, {"math.h", kHipDevStdH},
        {"cstdio", kHipDevStdH}, {"stdio.h", kHipDevStdH},
        {"cstdlib", kHipDevStdH}, {"stdlib.h", kHipDevStdH},
        {"cstring", kHipDevStdH}, {"string.h", kHipDevStdH},
        {"climits", kHipDevStdH}, {"limits.h", kHipDevStdH},
        {"cfloat", kHipDevStdH}, {"float.h", kHipDevStdH},
        {"cassert", kHipDevStdH}, {"assert.h", kHipDevStdH},
        {"algorithm", kHipDevStdH}, {"type_traits", kHipDevStdH}, {"utility", kHipDevStdH},
        {"mutex", "#pragma once\nnamespace std { struct mutex { void lock(){} void unlock(){} }; }\n"},
        {"atomic", "#pragma once\nnamespace std { template<class T> struct atomic { T v; atomic(T x=0):v(x){} T load()const{return v;} void store(T x){v=x;} }; }\n"},
        {"vector", kHipDevVectorH},
    };
    for (const auto& kv : std_headers) {
        add_vfile(in_set, 2 /*INCLUDE*/, kv.first, kv.second, std::strlen(kv.second));
    }
    for (const auto& vf : m.extra_includes) {
        add_vfile(in_set, 2 /*INCLUDE*/, vf.name.c_str(), vf.content.data(), vf.content.size());
    }
    add_vfile(in_set, 1 /*SOURCE*/, m.main_filename.c_str(), m.main_source.data(), m.main_source.size());

    g_comgr.create_action_info(&info);
    g_comgr.action_info_set_language(info, g_comgr_lang_hip);
    g_comgr.action_info_set_isa_name(info, g_comgr_isa.c_str());
    g_comgr.action_info_set_device_lib_linking(info, true);
    g_comgr.action_info_set_logging(info, true);
    const char* opts[] = {"-O3", "-std=c++17", "-fms-extensions", "-I.", "-Wno-unused-result", "-Wno-pass-failed"};
    g_comgr.action_info_set_option_list(info, opts, sizeof(opts) / sizeof(opts[0]));

    // Action 13 (Comgr 3.x): COMPILE_SOURCE_TO_RELOCATABLE
    int st1 = g_comgr.do_action(13, info, in_set, reloc_set);
    if (st1 != 0) {
        size_t lcnt = 0;
        if (g_comgr.action_data_count(reloc_set, 5 /*LOG*/, &lcnt) == 0 && lcnt > 0) {
            uint64_t d_log = 0;
            g_comgr.action_data_get_data(reloc_set, 5, 0, &d_log);
            size_t lsz = 0;
            g_comgr.get_data(d_log, &lsz, nullptr);
            std::string lbuf(lsz, '\0');
            g_comgr.get_data(d_log, &lsz, lbuf.data());
            std::fprintf(stderr, "[ERROR] [AMD Backend] Comgr compile failed for '%s':\n%s\n", m.tag.c_str(), lbuf.c_str());
            g_comgr.release_data(d_log);
        }
        g_comgr.destroy_action_info(info);
        g_comgr.destroy_data_set(exec_set);
        g_comgr.destroy_data_set(reloc_set);
        g_comgr.destroy_data_set(in_set);
        return false;
    }

    // Action 7 (Comgr 3.x): LINK_RELOCATABLE_TO_EXECUTABLE
    g_comgr.create_action_info(&link_info);
    g_comgr.action_info_set_isa_name(link_info, g_comgr_isa.c_str());
    g_comgr.action_info_set_logging(link_info, true);
    int st2 = g_comgr.do_action(7, link_info, reloc_set, exec_set);
    bool ok = false;
    if (st2 == 0) {
        size_t ecnt = 0;
        if (g_comgr.action_data_count(exec_set, 8 /*EXECUTABLE*/, &ecnt) == 0 && ecnt > 0) {
            uint64_t d_exe = 0;
            g_comgr.action_data_get_data(exec_set, 8, 0, &d_exe);
            size_t esz = 0;
            g_comgr.get_data(d_exe, &esz, nullptr);
            if (esz > 0) {
                out_hsaco.resize(esz);
                g_comgr.get_data(d_exe, &esz, out_hsaco.data());
                ok = true;
            }
            g_comgr.release_data(d_exe);
        }
    }

    g_comgr.destroy_action_info(link_info);
    g_comgr.destroy_action_info(info);
    g_comgr.destroy_data_set(exec_set);
    g_comgr.destroy_data_set(reloc_set);
    g_comgr.destroy_data_set(in_set);
    return ok;
}

static bool ensure_module_loaded(ModuleId mod_id) {
    if (!ensure_runtime_initialized()) return false;
    RegisteredModule& m = get_modules()[mod_id];
    std::lock_guard<std::mutex> lock(m.mtx);
    if (m.compiled) return m.hip_module != nullptr;
    if (!m.registered) return false;
    m.compiled = true;

    // Compute cache key over ISA + headers + source
    uint64_t hash = 14695981039346656037ULL;
    const char* cache_ver = "moecher_amd_hsaco_v1";
    hash = fnv1a_update(hash, cache_ver, std::strlen(cache_ver));
    hash = fnv1a_update(hash, g_comgr_isa.data(), g_comgr_isa.size());
    hash = fnv1a_update(hash, kHipDevCudaRuntimeH, std::strlen(kHipDevCudaRuntimeH));
    hash = fnv1a_update(hash, kHipDevCudaFp16H, std::strlen(kHipDevCudaFp16H));
    hash = fnv1a_update(hash, kHipDevCudaBf16H, std::strlen(kHipDevCudaBf16H));
    hash = fnv1a_update(hash, kHipDevCudaFp8H, std::strlen(kHipDevCudaFp8H));
    for (const auto& vf : m.extra_includes) {
        hash = fnv1a_update(hash, vf.name.data(), vf.name.size());
        hash = fnv1a_update(hash, vf.content.data(), vf.content.size());
    }
    hash = fnv1a_update(hash, m.main_source.data(), m.main_source.size());

    std::error_code ec;
    std::filesystem::path cache_dir = std::filesystem::path("build") / "amd_hsaco_cache";
    if (!std::filesystem::exists("build", ec)) {
        cache_dir = std::filesystem::temp_directory_path(ec) / "moecher_amd_hsaco_cache";
    }
    std::filesystem::create_directories(cache_dir, ec);

    char hex_buf[32];
    std::snprintf(hex_buf, sizeof(hex_buf), "%016llx", static_cast<unsigned long long>(hash));
    std::filesystem::path hsaco_path = cache_dir / (g_gcn_arch + "_" + m.tag + "_" + hex_buf + ".hsaco");

    std::vector<char> hsaco;
    if (std::filesystem::exists(hsaco_path, ec)) {
        std::ifstream ifs(hsaco_path, std::ios::binary | std::ios::ate);
        if (ifs) {
            auto sz = ifs.tellg();
            if (sz > 64) {
                hsaco.resize(static_cast<size_t>(sz));
                ifs.seekg(0);
                ifs.read(hsaco.data(), sz);
            }
        }
    }

    if (hsaco.empty()) {
        auto t0 = std::chrono::steady_clock::now();
        std::printf("[INFO] [AMD Backend] Compiling native %s GPU module '%s' (first-run cache build)...\n",
                    g_gcn_arch.c_str(), m.tag.c_str());
        std::fflush(stdout);
        if (!compile_comgr_hsaco(m, hsaco)) {
            return false;
        }
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        std::printf("[INFO] [AMD Backend] Compiled '%s' -> %.2f MB HSACO in %.2fs (cached at %s)\n",
                    m.tag.c_str(), hsaco.size() / (1024.0 * 1024.0), sec, hsaco_path.string().c_str());
        std::fflush(stdout);

        std::filesystem::path tmp_path = hsaco_path;
        tmp_path += ".tmp";
        {
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            if (ofs) ofs.write(hsaco.data(), static_cast<std::streamsize>(hsaco.size()));
        }
        std::filesystem::rename(tmp_path, hsaco_path, ec);
    }

    index_elf_symbols(hsaco, m.canonical_to_mangled);

    int rc = g_hip.hipModuleLoadData(&m.hip_module, hsaco.data());
    if (rc != 0 || !m.hip_module) {
        std::fprintf(stderr, "[ERROR] [AMD Backend] hipModuleLoadData failed for '%s' (rc=%d)\n", m.tag.c_str(), rc);
        m.hip_module = nullptr;
        return false;
    }

    // Eagerly resolve and configure all exported kernels outside stream capture
    for (const auto& kv : m.canonical_to_mangled) {
        const std::string& mangled = kv.second;
        void* fn = nullptr;
        auto fit = m.func_cache.find(mangled);
        if (fit != m.func_cache.end()) {
            fn = fit->second;
        } else if (g_hip.hipModuleGetFunction(&fn, m.hip_module, mangled.c_str()) == 0 && fn) {
            if (g_hip.hipFuncSetAttribute) {
                g_hip.hipFuncSetAttribute(fn, 0, static_cast<int>(g_max_lds_per_block));
                if (g_hip.hipGetLastError) g_hip.hipGetLastError();
            }
            m.func_cache[mangled] = fn;
        }
        if (fn) {
            m.func_cache[kv.first] = fn;
            if (m.ptr_to_name.find(fn) == m.ptr_to_name.end() || kv.first.rfind("_Z", 0) != 0) {
                m.ptr_to_name[fn] = kv.first;
            }
        }
    }
    return true;
}

} // namespace

// ── Public Internal AMD Runtime C++ Functions ──────────────────────────────────

bool ensure_runtime_initialized() {
    std::call_once(g_init_once, init_runtime_impl);
    return g_runtime_ok;
}

const std::string& get_gpu_arch_name() {
    ensure_runtime_initialized();
    return g_gcn_arch;
}

bool is_rdna4_gfx12() {
    ensure_runtime_initialized();
    return g_gcn_arch.rfind("gfx12", 0) == 0;
}

bool is_rdna3_gfx11() {
    ensure_runtime_initialized();
    return g_gcn_arch.rfind("gfx11", 0) == 0;
}

size_t get_max_lds_bytes_per_block() {
    ensure_runtime_initialized();
    return g_max_lds_per_block;
}

void register_module_source(
    ModuleId mod_id,
    const char* module_tag,
    const std::string& main_filename,
    const std::string& main_source,
    const std::vector<VirtualFile>& extra_includes)
{
    RegisteredModule& m = get_modules()[mod_id];
    std::lock_guard<std::mutex> lock(m.mtx);
    m.tag = module_tag;
    m.main_filename = main_filename;
    m.main_source = main_source;
    m.extra_includes = extra_includes;
    m.registered = true;
}

void* resolve_kernel_by_c_name(ModuleId mod_id, const char* c_symbol_name) {
    if (!ensure_module_loaded(mod_id) || !c_symbol_name) return nullptr;
    RegisteredModule& m = get_modules()[mod_id];
    std::lock_guard<std::mutex> lock(m.mtx);
    auto it = m.func_cache.find(c_symbol_name);
    if (it != m.func_cache.end()) return it->second;

    void* fn = nullptr;
    int rc = g_hip.hipModuleGetFunction(&fn, m.hip_module, c_symbol_name);
    if (rc != 0 || !fn) {
        std::fprintf(stderr, "[ERROR] [AMD Backend] hipModuleGetFunction failed for C symbol '%s' in '%s' (rc=%d)\n",
                     c_symbol_name, m.tag.c_str(), rc);
        return nullptr;
    }
    if (g_hip.hipFuncSetAttribute) {
        // In HIP runtime, hipFuncAttributeMaxDynamicSharedMemorySize = 0
        g_hip.hipFuncSetAttribute(fn, 0, static_cast<int>(g_max_lds_per_block));
        if (g_hip.hipGetLastError) g_hip.hipGetLastError();
    }
    m.func_cache[c_symbol_name] = fn;
    return fn;
}

void* resolve_kernel_by_funcsig(ModuleId mod_id, const char* func_sig) {
    if (!ensure_module_loaded(mod_id)) return nullptr;
    std::string canon = canonical_from_funcsig(func_sig);
    RegisteredModule& m = get_modules()[mod_id];
    std::string mangled;
    {
        std::lock_guard<std::mutex> lock(m.mtx);
        auto fit = m.func_cache.find(canon);
        if (fit != m.func_cache.end()) return fit->second;

        auto sit = m.canonical_to_mangled.find(canon);
        if (sit != m.canonical_to_mangled.end()) {
            mangled = sit->second;
        } else {
            std::fprintf(stderr, "[ERROR] [AMD Backend] Could not resolve kernel '%s' (from '%s') in module '%s'\n",
                         canon.c_str(), func_sig ? func_sig : "", m.tag.c_str());
            return nullptr;
        }
    }
    void* fn = resolve_kernel_by_c_name(mod_id, mangled.c_str());
    if (fn) {
        std::lock_guard<std::mutex> lock(m.mtx);
        m.func_cache[canon] = fn;
    }
    return fn;
}

void launch_raw_kernel(void* hip_func, const LaunchConfig& cfg, void** kernel_params) {
    if (!hip_func || !g_hip.hipModuleLaunchKernel) return;
    if (cfg.grid.x == 0 || cfg.grid.y == 0 || cfg.grid.z == 0) return;
    size_t smem = cfg.shared_mem;
    if (smem > g_max_lds_per_block) {
        smem = g_max_lds_per_block;
    }
    int rc = g_hip.hipModuleLaunchKernel(
        hip_func,
        cfg.grid.x, cfg.grid.y, cfg.grid.z,
        cfg.block.x, cfg.block.y, cfg.block.z,
        static_cast<unsigned int>(smem),
        cfg.stream,
        kernel_params,
        nullptr);
    if (rc != 0) {
        const char* err_s = g_hip.hipGetErrorString ? g_hip.hipGetErrorString(rc) : "unknown";
        std::fprintf(stderr, "[ERROR] [AMD Backend] hipModuleLaunchKernel failed (rc=%d: %s) grid=(%u,%u,%u) block=(%u,%u,%u) smem=%zu\n",
                     rc, err_s, cfg.grid.x, cfg.grid.y, cfg.grid.z, cfg.block.x, cfg.block.y, cfg.block.z, smem);
    } else {
        static const bool s_sync_each = (std::getenv("MOECHER_AMD_SYNC_LAUNCH") != nullptr);
        if (s_sync_each && g_hip.hipDeviceSynchronize) {
            int s_rc = g_hip.hipDeviceSynchronize();
            if (s_rc != 0) {
                std::string kname = "unknown";
                for (int mid = 0; mid < MOD_COUNT; ++mid) {
                    auto& m = get_modules()[mid];
                    std::lock_guard<std::mutex> lk(m.mtx);
                    auto it = m.ptr_to_name.find(hip_func);
                    if (it != m.ptr_to_name.end()) { kname = it->second; break; }
                }
                const char* err_s = g_hip.hipGetErrorString ? g_hip.hipGetErrorString(s_rc) : "unknown";
                std::fprintf(stderr, "[ERROR] [AMD Backend] Kernel '%s' faulted on sync (rc=%d: %s) grid=(%u,%u,%u) block=(%u,%u,%u) smem=%zu\n",
                             kname.c_str(), s_rc, err_s, cfg.grid.x, cfg.grid.y, cfg.grid.z, cfg.block.x, cfg.block.y, cfg.block.z, smem);
                std::fflush(stderr);
                std::abort();
            }
        }
    }
}

static thread_local LaunchConfig g_tls_cfg_stack[16];
static thread_local int g_tls_cfg_depth = 0;

void tls_push_launch_cfg(const LaunchConfig& cfg) {
    if (g_tls_cfg_depth < 16) {
        g_tls_cfg_stack[g_tls_cfg_depth++] = cfg;
    }
}

LaunchConfig tls_pop_launch_cfg() {
    if (g_tls_cfg_depth > 0) {
        return g_tls_cfg_stack[--g_tls_cfg_depth];
    }
    return LaunchConfig{dim3(1, 1, 1), dim3(1, 1, 1), 0, nullptr};
}

} // namespace moecher_amd

// ── Exported C Functions Backing <cuda_runtime.h> ──────────────────────────────

using namespace moecher_amd;

extern "C" {

cudaError_t moecher_amd_malloc(void** devPtr, size_t size) {
    if (!ensure_runtime_initialized() || !g_hip.hipMalloc) return cudaErrorInitializationError;
    if (size == 0) { *devPtr = nullptr; return cudaSuccess; }
    return map_hip_err(g_hip.hipMalloc(devPtr, size));
}

cudaError_t moecher_amd_free(void* devPtr) {
    if (!devPtr) return cudaSuccess;
    if (!ensure_runtime_initialized() || !g_hip.hipFree) return cudaErrorInitializationError;
    return map_hip_err(g_hip.hipFree(devPtr));
}

cudaError_t moecher_amd_malloc_host(void** ptr, size_t size, unsigned int flags) {
    if (!ensure_runtime_initialized() || !g_hip.hipHostMalloc) return cudaErrorInitializationError;
    if (size == 0) { *ptr = nullptr; return cudaSuccess; }
    return map_hip_err(g_hip.hipHostMalloc(ptr, size, flags));
}

cudaError_t moecher_amd_free_host(void* ptr) {
    if (!ptr) return cudaSuccess;
    if (!ensure_runtime_initialized() || !g_hip.hipHostFree) return cudaErrorInitializationError;
    return map_hip_err(g_hip.hipHostFree(ptr));
}

cudaError_t moecher_amd_malloc_managed(void** devPtr, size_t size, unsigned int flags) {
    if (!ensure_runtime_initialized()) return cudaErrorInitializationError;
    if (g_hip.hipMallocManaged) return map_hip_err(g_hip.hipMallocManaged(devPtr, size, flags));
    return moecher_amd_malloc(devPtr, size);
}

cudaError_t moecher_amd_host_register(void* ptr, size_t size, unsigned int flags) {
    if (!ptr || size == 0) return cudaSuccess;
    if (!ensure_runtime_initialized() || !g_hip.hipHostRegister) return cudaSuccess;
    int rc = g_hip.hipHostRegister(ptr, size, flags);
    if (rc != 0 && g_hip.hipGetLastError) g_hip.hipGetLastError(); // non-fatal on Windows WDDM if large
    return cudaSuccess;
}

cudaError_t moecher_amd_host_unregister(void* ptr) {
    if (!ptr || !ensure_runtime_initialized() || !g_hip.hipHostUnregister) return cudaSuccess;
    g_hip.hipHostUnregister(ptr);
    return cudaSuccess;
}

cudaError_t moecher_amd_host_get_device_pointer(void** pDevice, void* pHost, unsigned int flags) {
    if (!ensure_runtime_initialized() || !g_hip.hipHostGetDevicePointer) return cudaErrorNotSupported;
    return map_hip_err(g_hip.hipHostGetDevicePointer(pDevice, pHost, flags));
}

cudaError_t moecher_amd_memcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
    if (count == 0) return cudaSuccess;
    if (!ensure_runtime_initialized() || !g_hip.hipMemcpy) return cudaErrorInitializationError;
    return map_hip_err(g_hip.hipMemcpy(dst, src, count, static_cast<int>(kind)));
}

cudaError_t moecher_amd_memcpy_async(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream) {
    if (count == 0) return cudaSuccess;
    if (!ensure_runtime_initialized() || !g_hip.hipMemcpyAsync) return cudaErrorInitializationError;
    if (kind == cudaMemcpyHostToDevice && src) {
        int capturing = 0;
        bool is_cap = (g_hip.hipStreamIsCapturing && g_hip.hipStreamIsCapturing(stream, &capturing) == 0 && capturing != 0);
        if (!is_cap) {
            if (count <= kH2DStageSlotBytes && g_h2d_stage_ring) {
                std::lock_guard<std::mutex> rlk(g_h2d_ring_mtx);
                const uint32_t idx = g_h2d_stage_idx++;
                const uint32_t slot = idx & (kH2DStageSlots - 1u);
                const uint32_t g = slot / kH2DStageGroupSlots;
                const uint32_t in_g = slot & (kH2DStageGroupSlots - 1u);

                auto record_group_stream = [&](uint32_t grp) {
                    if (!g_h2d_group_has_stream[grp]) return;
                    int ev_i = g_h2d_group_n_events[grp];
                    if (ev_i < 4 && g_h2d_group_events[grp][ev_i] && g_hip.hipEventRecord) {
                        g_hip.hipEventRecord(g_h2d_group_events[grp][ev_i], g_h2d_group_cur_stream[grp]);
                        g_h2d_group_n_events[grp] = ev_i + 1;
                    } else if (g_hip.hipStreamSynchronize) {
                        g_hip.hipStreamSynchronize(g_h2d_group_cur_stream[grp]);
                    }
                    g_h2d_group_has_stream[grp] = false;
                };

                if (in_g == 0) {
                    if (idx > 0) {
                        record_group_stream((g + kH2DStageGroups - 1u) & (kH2DStageGroups - 1u));
                    }
                    for (int k = 0; k < g_h2d_group_n_events[g]; ++k) {
                        void* ev = g_h2d_group_events[g][k];
                        if (ev && (!g_hip.hipEventQuery || g_hip.hipEventQuery(ev) != 0)) {
                            if (g_hip.hipEventSynchronize) g_hip.hipEventSynchronize(ev);
                        }
                    }
                    g_h2d_group_n_events[g] = 0;
                    g_h2d_group_has_stream[g] = false;
                } else if (g_h2d_group_has_stream[g] && g_h2d_group_cur_stream[g] != stream) {
                    record_group_stream(g);
                }

                uint8_t* stage_ptr = g_h2d_stage_ring + static_cast<size_t>(slot) * kH2DStageSlotBytes;
                std::memcpy(stage_ptr, src, count);
                int rc = g_hip.hipMemcpyAsync(dst, stage_ptr, count, static_cast<int>(kind), stream);
                if (rc == 0) {
                    g_h2d_group_cur_stream[g] = stream;
                    g_h2d_group_has_stream[g] = true;
                }
                return map_hip_err(rc);
            }
            if (count >= (8ULL * 1024ULL * 1024ULL) && g_hip.hipStreamSynchronize) {
                int rc = g_hip.hipMemcpyAsync(dst, src, count, static_cast<int>(kind), stream);
                if (rc == 0) g_hip.hipStreamSynchronize(stream);
                return map_hip_err(rc);
            }
        }
    }
    return map_hip_err(g_hip.hipMemcpyAsync(dst, src, count, static_cast<int>(kind), stream));
}

cudaError_t moecher_amd_memcpy_peer_async(void* dst, int dstDevice, const void* src, int srcDevice, size_t count, cudaStream_t stream) {
    if (count == 0) return cudaSuccess;
    if (!ensure_runtime_initialized()) return cudaErrorInitializationError;
    if (g_hip.hipMemcpyPeerAsync) return map_hip_err(g_hip.hipMemcpyPeerAsync(dst, dstDevice, src, srcDevice, count, stream));
    return moecher_amd_memcpy_async(dst, src, count, cudaMemcpyDefault, stream);
}

cudaError_t moecher_amd_memset(void* devPtr, int value, size_t count) {
    if (count == 0) return cudaSuccess;
    if (!ensure_runtime_initialized() || !g_hip.hipMemset) return cudaErrorInitializationError;
    return map_hip_err(g_hip.hipMemset(devPtr, value, count));
}

cudaError_t moecher_amd_memset_async(void* devPtr, int value, size_t count, cudaStream_t stream) {
    if (count == 0) return cudaSuccess;
    if (!ensure_runtime_initialized() || !g_hip.hipMemsetAsync) return cudaErrorInitializationError;
    return map_hip_err(g_hip.hipMemsetAsync(devPtr, value, count, stream));
}

cudaError_t moecher_amd_get_device_count(int* count) {
    if (!count) return cudaErrorInvalidValue;
    if (!ensure_runtime_initialized() || !g_hip.hipGetDeviceCount) { *count = 0; return cudaErrorNoDevice; }
    return map_hip_err(g_hip.hipGetDeviceCount(count));
}

cudaError_t moecher_amd_get_device(int* device) {
    if (!device) return cudaErrorInvalidValue;
    if (!ensure_runtime_initialized() || !g_hip.hipGetDevice) { *device = 0; return cudaSuccess; }
    return map_hip_err(g_hip.hipGetDevice(device));
}

cudaError_t moecher_amd_set_device(int device) {
    if (!ensure_runtime_initialized() || !g_hip.hipSetDevice) return cudaErrorInitializationError;
    return map_hip_err(g_hip.hipSetDevice(device));
}

cudaError_t moecher_amd_set_device_flags(unsigned int flags) {
    if (!ensure_runtime_initialized()) return cudaErrorInitializationError;
    if (g_hip.hipSetDeviceFlags) g_hip.hipSetDeviceFlags(flags);
    return cudaSuccess;
}

cudaError_t moecher_amd_get_device_properties(cudaDeviceProp* prop, int device) {
    if (!prop) return cudaErrorInvalidValue;
    if (!ensure_runtime_initialized()) return cudaErrorInitializationError;
    std::memset(prop, 0, sizeof(*prop));

    char name_buf[256] = {0};
    if (g_hip.hipDeviceGetName && g_hip.hipDeviceGetName(name_buf, 255, device) == 0 && name_buf[0]) {
        std::snprintf(prop->name, sizeof(prop->name), "%s [%s]", name_buf, g_gcn_arch.c_str());
    } else {
        std::snprintf(prop->name, sizeof(prop->name), "%s [%s]", g_gpu_name.c_str(), g_gcn_arch.c_str());
    }
    std::snprintf(prop->gcnArchName, sizeof(prop->gcnArchName), "%s", g_gcn_arch.c_str());

    size_t total_m = g_total_vram;
    if (device != 0 && g_hip.hipDeviceTotalMem) g_hip.hipDeviceTotalMem(&total_m, device);
    prop->totalGlobalMem = total_m;
    prop->sharedMemPerBlock = g_max_lds_per_block;
    prop->sharedMemPerBlockOptin = g_max_lds_per_block;
    prop->sharedMemPerMultiprocessor = g_max_lds_per_block * 2;
    prop->regsPerBlock = 65536;
    prop->warpSize = g_warp_size;
    prop->maxThreadsPerBlock = 1024;
    prop->maxThreadsDim[0] = 1024;
    prop->maxThreadsDim[1] = 1024;
    prop->maxThreadsDim[2] = 1024;
    prop->maxGridSize[0] = 2147483647;
    prop->maxGridSize[1] = 65535;
    prop->maxGridSize[2] = 65535;
    // Report Compute 9.0 so GpuCapabilities enables modern BF16/FP8 features while cleanly routing
    // Blackwell-only sm_120a inline-PTX FP4 mma.sync paths to our fast RDNA SIMT LUT + WMMA BF16 kernels!
    prop->major = 9;
    prop->minor = 0;
    prop->multiProcessorCount = g_num_cus;
    prop->canMapHostMemory = 1;
    prop->concurrentKernels = 1;
    prop->unifiedAddressing = 1;
    prop->l2CacheSize = g_l2_bytes;
    prop->persistingL2CacheMaxSize = 0;
    prop->maxThreadsPerMultiProcessor = 2048;
    return cudaSuccess;
}

#if defined(_WIN32) || defined(_WIN64)
static size_t query_wddm_adapter_used_vram_bytes(size_t hip_total_bytes) {
    static std::once_flag s_dxgi_once;
    static wchar_t s_luid_prefix[64] = {0};
    std::call_once(s_dxgi_once, [hip_total_bytes]() {
        HMODULE hDxgi = LoadLibraryA("dxgi.dll");
        if (!hDxgi) return;
        using CreateDXGIFactory1_t = HRESULT(WINAPI*)(REFIID, void**);
        auto fnCreate = reinterpret_cast<CreateDXGIFactory1_t>(GetProcAddress(hDxgi, "CreateDXGIFactory1"));
        if (!fnCreate) return;
        IDXGIFactory1* factory = nullptr;
        if (FAILED(fnCreate(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) || !factory) return;
        IDXGIAdapter1* adapter = nullptr;
        size_t best_diff = static_cast<size_t>(-1);
        LUID best_luid{};
        bool found = false;
        for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 desc{};
            if (SUCCEEDED(adapter->GetDesc1(&desc))) {
                if (desc.VendorId == 0x1002 && desc.DedicatedVideoMemory > 0) {
                    const size_t vmem = static_cast<size_t>(desc.DedicatedVideoMemory);
                    const size_t diff = (vmem > hip_total_bytes) ? (vmem - hip_total_bytes) : (hip_total_bytes - vmem);
                    if (!found || diff < best_diff) {
                        best_diff = diff;
                        best_luid = desc.AdapterLuid;
                        found = true;
                    }
                }
            }
            adapter->Release();
        }
        factory->Release();
        if (found) {
            std::swprintf(s_luid_prefix, 64, L"luid_0x%08lx_0x%08lx",
                          static_cast<unsigned long>(best_luid.HighPart),
                          static_cast<unsigned long>(best_luid.LowPart));
        }
    });

    static HMODULE s_pdh = LoadLibraryA("pdh.dll");
    if (!s_pdh) return 0;
    using PdhOpenQueryW_t        = long(WINAPI*)(LPCWSTR, DWORD_PTR, HANDLE*);
    using PdhAddEnglishCounterW_t = long(WINAPI*)(HANDLE, LPCWSTR, DWORD_PTR, HANDLE*);
    using PdhCollectQueryData_t  = long(WINAPI*)(HANDLE);
    struct PdhFmtValue {
        DWORD    CStatus;
        LONGLONG largeValue;
    };
    struct PdhFmtItemW {
        LPWSTR      szName;
        PdhFmtValue FmtValue;
    };
    using PdhGetFormattedCounterArrayW_t = long(WINAPI*)(HANDLE, DWORD, DWORD*, DWORD*, PdhFmtItemW*);
    using PdhCloseQuery_t                = long(WINAPI*)(HANDLE);

    static auto fnOpen    = reinterpret_cast<PdhOpenQueryW_t>(GetProcAddress(s_pdh, "PdhOpenQueryW"));
    static auto fnAdd     = reinterpret_cast<PdhAddEnglishCounterW_t>(GetProcAddress(s_pdh, "PdhAddEnglishCounterW"));
    static auto fnCollect = reinterpret_cast<PdhCollectQueryData_t>(GetProcAddress(s_pdh, "PdhCollectQueryData"));
    static auto fnGetArr  = reinterpret_cast<PdhGetFormattedCounterArrayW_t>(GetProcAddress(s_pdh, "PdhGetFormattedCounterArrayW"));
    static auto fnClose   = reinterpret_cast<PdhCloseQuery_t>(GetProcAddress(s_pdh, "PdhCloseQuery"));
    if (!fnOpen || !fnAdd || !fnCollect || !fnGetArr || !fnClose) return 0;

    HANDLE hQuery = nullptr;
    if (fnOpen(nullptr, 0, &hQuery) != 0 || !hQuery) return 0;
    HANDLE hCounter = nullptr;
    size_t used_bytes = 0;
    if (fnAdd(hQuery, L"\\GPU Adapter Memory(*)\\Dedicated Usage", 0, &hCounter) == 0 &&
        fnCollect(hQuery) == 0) {
        DWORD buf_sz = 0, item_cnt = 0;
        constexpr DWORD kPdhFmtLarge = 0x00000400;
        fnGetArr(hCounter, kPdhFmtLarge, &buf_sz, &item_cnt, nullptr);
        if (buf_sz > 0 && item_cnt > 0) {
            std::vector<uint8_t> buf(buf_sz);
            auto* items = reinterpret_cast<PdhFmtItemW*>(buf.data());
            if (fnGetArr(hCounter, kPdhFmtLarge, &buf_sz, &item_cnt, items) == 0) {
                size_t matched_sum = 0;
                size_t max_any = 0;
                const size_t pfx_len = std::wcslen(s_luid_prefix);
                for (DWORD i = 0; i < item_cnt; ++i) {
                    if (!items[i].szName || items[i].FmtValue.largeValue <= 0) continue;
                    const size_t val = static_cast<size_t>(items[i].FmtValue.largeValue);
                    if (val > max_any) max_any = val;
                    if (pfx_len > 0 && _wcsnicmp(items[i].szName, s_luid_prefix, pfx_len) == 0) {
                        matched_sum += val;
                    }
                }
                used_bytes = (pfx_len > 0 && matched_sum > 0) ? matched_sum : max_any;
            }
        }
    }
    fnClose(hQuery);
    return used_bytes;
}
#endif

cudaError_t moecher_amd_mem_get_info(size_t* free_bytes, size_t* total_bytes) {
    if (!ensure_runtime_initialized() || !g_hip.hipMemGetInfo) return cudaErrorInitializationError;
    size_t hip_free = 0, hip_total = 0;
    cudaError_t st = map_hip_err(g_hip.hipMemGetInfo(&hip_free, &hip_total));
    if (st != cudaSuccess) return st;
#if defined(_WIN32) || defined(_WIN64)
    const size_t wddm_used = query_wddm_adapter_used_vram_bytes(hip_total);
    if (wddm_used > 0) {
        const size_t phys_free = (hip_total > wddm_used) ? (hip_total - wddm_used) : 0;
        if (phys_free < hip_free) hip_free = phys_free;
    }
#endif
    if (free_bytes)  *free_bytes  = hip_free;
    if (total_bytes) *total_bytes = hip_total;
    return cudaSuccess;
}

cudaError_t moecher_amd_device_synchronize(void) {
    if (!ensure_runtime_initialized() || !g_hip.hipDeviceSynchronize) return cudaErrorInitializationError;
    return map_hip_err(g_hip.hipDeviceSynchronize());
}

cudaError_t moecher_amd_device_set_limit(cudaLimit limit, size_t value) {
    (void)limit; (void)value;
    return cudaSuccess;
}

cudaError_t moecher_amd_device_can_access_peer(int* canAccessPeer, int device, int peerDevice) {
    if (!canAccessPeer) return cudaErrorInvalidValue;
    if (!ensure_runtime_initialized() || !g_hip.hipDeviceCanAccessPeer) { *canAccessPeer = 0; return cudaSuccess; }
    return map_hip_err(g_hip.hipDeviceCanAccessPeer(canAccessPeer, device, peerDevice));
}

cudaError_t moecher_amd_device_enable_peer_access(int peerDevice, unsigned int flags) {
    if (!ensure_runtime_initialized() || !g_hip.hipDeviceEnablePeerAccess) return cudaErrorNotSupported;
    return map_hip_err(g_hip.hipDeviceEnablePeerAccess(peerDevice, flags));
}

cudaError_t moecher_amd_stream_create(cudaStream_t* pStream) {
    if (!ensure_runtime_initialized() || !g_hip.hipStreamCreate) return cudaErrorInitializationError;
    return map_hip_err(g_hip.hipStreamCreate(pStream));
}

cudaError_t moecher_amd_stream_create_with_flags(cudaStream_t* pStream, unsigned int flags) {
    if (!ensure_runtime_initialized() || !g_hip.hipStreamCreateWithFlags) return cudaErrorInitializationError;
    return map_hip_err(g_hip.hipStreamCreateWithFlags(pStream, flags));
}

cudaError_t moecher_amd_stream_destroy(cudaStream_t stream) {
    if (!stream || !ensure_runtime_initialized() || !g_hip.hipStreamDestroy) return cudaSuccess;
    return map_hip_err(g_hip.hipStreamDestroy(stream));
}

cudaError_t moecher_amd_stream_synchronize(cudaStream_t stream) {
    if (!ensure_runtime_initialized() || !g_hip.hipStreamSynchronize) return cudaErrorInitializationError;
    return map_hip_err(g_hip.hipStreamSynchronize(stream));
}

cudaError_t moecher_amd_stream_query(cudaStream_t stream) {
    if (!ensure_runtime_initialized() || !g_hip.hipStreamQuery) return cudaErrorInitializationError;
    return map_hip_err(g_hip.hipStreamQuery(stream));
}

cudaError_t moecher_amd_stream_wait_event(cudaStream_t stream, cudaEvent_t event, unsigned int flags) {
    if (!ensure_runtime_initialized() || !g_hip.hipStreamWaitEvent) return cudaErrorInitializationError;
    return map_hip_err(g_hip.hipStreamWaitEvent(stream, event, flags));
}

cudaError_t moecher_amd_stream_set_attribute(cudaStream_t stream, cudaStreamAttrID attr, const cudaStreamAttrValue* value) {
    (void)stream; (void)attr; (void)value;
    return cudaSuccess;
}

cudaError_t moecher_amd_event_create(cudaEvent_t* event) {
    if (!ensure_runtime_initialized() || !g_hip.hipEventCreate) return cudaErrorInitializationError;
    return map_hip_err(g_hip.hipEventCreate(event));
}

cudaError_t moecher_amd_event_create_with_flags(cudaEvent_t* event, unsigned int flags) {
    if (!ensure_runtime_initialized() || !g_hip.hipEventCreateWithFlags) return cudaErrorInitializationError;
    return map_hip_err(g_hip.hipEventCreateWithFlags(event, flags));
}

cudaError_t moecher_amd_event_destroy(cudaEvent_t event) {
    if (!event || !ensure_runtime_initialized() || !g_hip.hipEventDestroy) return cudaSuccess;
    return map_hip_err(g_hip.hipEventDestroy(event));
}

cudaError_t moecher_amd_event_record(cudaEvent_t event, cudaStream_t stream) {
    if (!ensure_runtime_initialized() || !g_hip.hipEventRecord) return cudaErrorInitializationError;
    return map_hip_err(g_hip.hipEventRecord(event, stream));
}

cudaError_t moecher_amd_event_synchronize(cudaEvent_t event) {
    if (!ensure_runtime_initialized() || !g_hip.hipEventSynchronize) return cudaErrorInitializationError;
    return map_hip_err(g_hip.hipEventSynchronize(event));
}

cudaError_t moecher_amd_event_query(cudaEvent_t event) {
    if (!ensure_runtime_initialized() || !g_hip.hipEventQuery) return cudaErrorInitializationError;
    return map_hip_err(g_hip.hipEventQuery(event));
}

cudaError_t moecher_amd_event_elapsed_time(float* ms, cudaEvent_t start, cudaEvent_t end) {
    if (!ensure_runtime_initialized() || !g_hip.hipEventElapsedTime) return cudaErrorInitializationError;
    return map_hip_err(g_hip.hipEventElapsedTime(ms, start, end));
}

cudaError_t moecher_amd_stream_begin_capture(cudaStream_t stream, cudaStreamCaptureMode mode) {
    if (const char* env = std::getenv("MOECHER_AMD_DISABLE_GRAPHS")) {
        if (env[0] == '1') return cudaErrorNotSupported;
    }
    if (!ensure_runtime_initialized() || !g_hip.hipStreamBeginCapture) return cudaErrorNotSupported;
    if (g_hip.hipSetDevice) g_hip.hipSetDevice(0);
    // Pre-compile and pre-resolve any registered modules before HIP stream capture begins
    RegisteredModule* mods = get_modules();
    for (int id = 0; id < MOD_COUNT; ++id) {
        bool need_load = false;
        {
            std::lock_guard<std::mutex> lock(mods[id].mtx);
            need_load = mods[id].registered && !mods[id].compiled;
        }
        if (need_load) {
            ensure_module_loaded(static_cast<ModuleId>(id));
        }
    }
    return map_hip_err(g_hip.hipStreamBeginCapture(stream, static_cast<int>(mode)));
}

cudaError_t moecher_amd_stream_end_capture(cudaStream_t stream, cudaGraph_t* pGraph) {
    if (!ensure_runtime_initialized() || !g_hip.hipStreamEndCapture) return cudaErrorNotSupported;
    return map_hip_err(g_hip.hipStreamEndCapture(stream, pGraph));
}

cudaError_t moecher_amd_graph_instantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph, cudaGraphNode_t* pErrorNode, char* pLogBuffer, size_t bufferSize) {
    if (!ensure_runtime_initialized() || !g_hip.hipGraphInstantiate) return cudaErrorNotSupported;
    return map_hip_err(g_hip.hipGraphInstantiate(pGraphExec, graph, pErrorNode, pLogBuffer, bufferSize));
}

cudaError_t moecher_amd_graph_launch(cudaGraphExec_t graphExec, cudaStream_t stream) {
    if (!ensure_runtime_initialized() || !g_hip.hipGraphLaunch) return cudaErrorNotSupported;
    if (g_hip.hipSetDevice) g_hip.hipSetDevice(0);
    return map_hip_err(g_hip.hipGraphLaunch(graphExec, stream));
}

cudaError_t moecher_amd_graph_destroy(cudaGraph_t graph) {
    if (!graph || !ensure_runtime_initialized() || !g_hip.hipGraphDestroy) return cudaSuccess;
    return map_hip_err(g_hip.hipGraphDestroy(graph));
}

cudaError_t moecher_amd_graph_exec_destroy(cudaGraphExec_t graphExec) {
    if (!graphExec || !ensure_runtime_initialized() || !g_hip.hipGraphExecDestroy) return cudaSuccess;
    return map_hip_err(g_hip.hipGraphExecDestroy(graphExec));
}

cudaError_t moecher_amd_get_last_error(void) {
    if (!ensure_runtime_initialized() || !g_hip.hipGetLastError) return cudaSuccess;
    return map_hip_err(g_hip.hipGetLastError());
}

cudaError_t moecher_amd_peek_at_last_error(void) {
    if (!ensure_runtime_initialized() || !g_hip.hipPeekAtLastError) return cudaSuccess;
    return map_hip_err(g_hip.hipPeekAtLastError());
}

const char* moecher_amd_get_error_string(cudaError_t error) {
    if (error == cudaSuccess) return "cudaSuccess";
    if (g_hip.hipGetErrorString) return g_hip.hipGetErrorString(static_cast<int>(error));
    return "moecher_amd_hip_error";
}

} // extern "C"
