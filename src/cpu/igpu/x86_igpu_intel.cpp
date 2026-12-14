#include "x86_igpu.hpp"
#include "x86_igpu_cl_kernels.hpp"
#include "../cpu_moe_experts.hpp"
#include "../../logging.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define IGPU_CL_CALL __stdcall
#else
#include <dlfcn.h>
#define IGPU_CL_CALL
#endif

namespace moecher {
namespace x86_igpu {

// ============================================================================
// Minimal Self-Contained OpenCL 1.2 / 2.0 / 3.0 C ABI Declarations
// (Loaded dynamically at runtime via dlopen/LoadLibrary — zero SDK dependency)
// ============================================================================
namespace cl_abi {

using cl_int               = int32_t;
using cl_uint              = uint32_t;
using cl_ulong             = uint64_t;
using cl_bool              = cl_uint;
using cl_bitfield          = cl_ulong;
using cl_device_type       = cl_bitfield;
using cl_mem_flags         = cl_bitfield;
using cl_map_flags         = cl_bitfield;
using cl_command_queue_properties = cl_bitfield;
using cl_platform_info     = cl_uint;
using cl_device_info       = cl_uint;
using cl_program_build_info= cl_uint;

using cl_platform_id       = struct _cl_platform_id*;
using cl_device_id         = struct _cl_device_id*;
using cl_context           = struct _cl_context*;
using cl_command_queue     = struct _cl_command_queue*;
using cl_mem               = struct _cl_mem*;
using cl_program           = struct _cl_program*;
using cl_kernel            = struct _cl_kernel*;
using cl_event             = struct _cl_event*;

constexpr cl_int  CL_SUCCESS                        = 0;
constexpr cl_bool CL_TRUE                           = 1;
constexpr cl_bool CL_FALSE                          = 0;

constexpr cl_device_type CL_DEVICE_TYPE_GPU         = (1ULL << 2);

constexpr cl_device_info CL_DEVICE_TYPE_INFO        = 0x1000;
constexpr cl_device_info CL_DEVICE_VENDOR_ID        = 0x1001;
constexpr cl_device_info CL_DEVICE_MAX_COMPUTE_UNITS= 0x1002;
constexpr cl_device_info CL_DEVICE_MAX_CLOCK_FREQ   = 0x100C;
constexpr cl_device_info CL_DEVICE_MAX_MEM_ALLOC    = 0x1010;
constexpr cl_device_info CL_DEVICE_GLOBAL_MEM_SIZE  = 0x101F;
constexpr cl_device_info CL_DEVICE_NAME             = 0x102B;
constexpr cl_device_info CL_DEVICE_VENDOR           = 0x102C;
constexpr cl_device_info CL_DRIVER_VERSION          = 0x102D;
constexpr cl_device_info CL_DEVICE_VERSION          = 0x102F;
constexpr cl_device_info CL_DEVICE_EXTENSIONS       = 0x1030;
constexpr cl_device_info CL_DEVICE_HOST_UNIFIED_MEM = 0x1035;

constexpr cl_program_build_info CL_PROGRAM_BUILD_LOG = 0x1183;

constexpr cl_mem_flags CL_MEM_READ_WRITE            = (1ULL << 0);
constexpr cl_mem_flags CL_MEM_WRITE_ONLY            = (1ULL << 1);
constexpr cl_mem_flags CL_MEM_READ_ONLY             = (1ULL << 2);
constexpr cl_mem_flags CL_MEM_USE_HOST_PTR          = (1ULL << 3);
constexpr cl_mem_flags CL_MEM_ALLOC_HOST_PTR        = (1ULL << 4);
constexpr cl_mem_flags CL_MEM_COPY_HOST_PTR         = (1ULL << 5);

constexpr cl_map_flags CL_MAP_READ                  = (1ULL << 0);
constexpr cl_map_flags CL_MAP_WRITE                 = (1ULL << 1);

struct OpenClSymbols {
    void* lib_handle = nullptr;

    cl_int (IGPU_CL_CALL *GetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = nullptr;
    cl_int (IGPU_CL_CALL *GetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*) = nullptr;
    cl_int (IGPU_CL_CALL *GetDeviceInfo)(cl_device_id, cl_device_info, size_t, void*, size_t*) = nullptr;
    cl_context (IGPU_CL_CALL *CreateContext)(const intptr_t*, cl_uint, const cl_device_id*, void (IGPU_CL_CALL*)(const char*, const void*, size_t, void*), void*, cl_int*) = nullptr;
    cl_int (IGPU_CL_CALL *ReleaseContext)(cl_context) = nullptr;
    cl_command_queue (IGPU_CL_CALL *CreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*) = nullptr;
    cl_command_queue (IGPU_CL_CALL *CreateCommandQueueWithProperties)(cl_context, cl_device_id, const uint64_t*, cl_int*) = nullptr;
    cl_int (IGPU_CL_CALL *ReleaseCommandQueue)(cl_command_queue) = nullptr;
    cl_program (IGPU_CL_CALL *CreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*) = nullptr;
    cl_int (IGPU_CL_CALL *BuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void (IGPU_CL_CALL*)(cl_program, void*), void*) = nullptr;
    cl_int (IGPU_CL_CALL *GetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*) = nullptr;
    cl_int (IGPU_CL_CALL *ReleaseProgram)(cl_program) = nullptr;
    cl_kernel (IGPU_CL_CALL *CreateKernel)(cl_program, const char*, cl_int*) = nullptr;
    cl_int (IGPU_CL_CALL *ReleaseKernel)(cl_kernel) = nullptr;
    cl_int (IGPU_CL_CALL *SetKernelArg)(cl_kernel, cl_uint, size_t, const void*) = nullptr;
    cl_mem (IGPU_CL_CALL *CreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*) = nullptr;
    cl_int (IGPU_CL_CALL *ReleaseMemObject)(cl_mem) = nullptr;
    cl_int (IGPU_CL_CALL *EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (IGPU_CL_CALL *EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    void*  (IGPU_CL_CALL *EnqueueMapBuffer)(cl_command_queue, cl_mem, cl_bool, cl_map_flags, size_t, size_t, cl_uint, const cl_event*, cl_event*, cl_int*) = nullptr;
    cl_int (IGPU_CL_CALL *EnqueueUnmapMemObject)(cl_command_queue, cl_mem, void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (IGPU_CL_CALL *EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (IGPU_CL_CALL *Flush)(cl_command_queue) = nullptr;
    cl_int (IGPU_CL_CALL *Finish)(cl_command_queue) = nullptr;

    bool load() {
        if (lib_handle) return true;
#if defined(_WIN32)
        HMODULE h = LoadLibraryA("OpenCL.dll");
        lib_handle = reinterpret_cast<void*>(h);
        auto sym = [h](const char* name) -> void* {
            return h ? reinterpret_cast<void*>(GetProcAddress(h, name)) : nullptr;
        };
#elif defined(__APPLE__)
        const char* libs[] = {
            "/System/Library/Frameworks/OpenCL.framework/OpenCL",
            "libOpenCL.dylib"
        };
        for (const char* p : libs) {
            lib_handle = dlopen(p, RTLD_LAZY | RTLD_LOCAL);
            if (lib_handle) break;
        }
        auto sym = [this](const char* name) -> void* {
            return lib_handle ? dlsym(lib_handle, name) : nullptr;
        };
#else
        const char* libs[] = {
            "libOpenCL.so.1",
            "libOpenCL.so",
            "/usr/lib/x86_64-linux-gnu/libOpenCL.so.1",
            "/usr/lib64/libOpenCL.so.1"
        };
        for (const char* p : libs) {
            lib_handle = dlopen(p, RTLD_LAZY | RTLD_LOCAL);
            if (lib_handle) break;
        }
        auto sym = [this](const char* name) -> void* {
            return lib_handle ? dlsym(lib_handle, name) : nullptr;
        };
#endif
        if (!lib_handle) return false;

        #define LOAD_CL_SYM(field) \
            field = reinterpret_cast<decltype(field)>(sym("cl" #field))

        LOAD_CL_SYM(GetPlatformIDs);
        LOAD_CL_SYM(GetDeviceIDs);
        LOAD_CL_SYM(GetDeviceInfo);
        LOAD_CL_SYM(CreateContext);
        LOAD_CL_SYM(ReleaseContext);
        LOAD_CL_SYM(CreateCommandQueue);
        LOAD_CL_SYM(CreateCommandQueueWithProperties);
        LOAD_CL_SYM(ReleaseCommandQueue);
        LOAD_CL_SYM(CreateProgramWithSource);
        LOAD_CL_SYM(BuildProgram);
        LOAD_CL_SYM(GetProgramBuildInfo);
        LOAD_CL_SYM(ReleaseProgram);
        LOAD_CL_SYM(CreateKernel);
        LOAD_CL_SYM(ReleaseKernel);
        LOAD_CL_SYM(SetKernelArg);
        LOAD_CL_SYM(CreateBuffer);
        LOAD_CL_SYM(ReleaseMemObject);
        LOAD_CL_SYM(EnqueueWriteBuffer);
        LOAD_CL_SYM(EnqueueReadBuffer);
        LOAD_CL_SYM(EnqueueMapBuffer);
        LOAD_CL_SYM(EnqueueUnmapMemObject);
        LOAD_CL_SYM(EnqueueNDRangeKernel);
        LOAD_CL_SYM(Flush);
        LOAD_CL_SYM(Finish);
        #undef LOAD_CL_SYM

        const bool ok = GetPlatformIDs && GetDeviceIDs && GetDeviceInfo &&
                        CreateContext && ReleaseContext &&
                        (CreateCommandQueueWithProperties || CreateCommandQueue) &&
                        ReleaseCommandQueue && CreateProgramWithSource && BuildProgram &&
                        GetProgramBuildInfo && ReleaseProgram && CreateKernel && ReleaseKernel &&
                        SetKernelArg && CreateBuffer && ReleaseMemObject &&
                        EnqueueWriteBuffer && EnqueueReadBuffer &&
                        EnqueueNDRangeKernel && Flush && Finish;
        if (!ok) {
            unload();
            return false;
        }
        return true;
    }

    void unload() {
        if (!lib_handle) return;
#if defined(_WIN32)
        FreeLibrary(reinterpret_cast<HMODULE>(lib_handle));
#else
        dlclose(lib_handle);
#endif
        lib_handle = nullptr;
    }
};

} // namespace cl_abi

// ============================================================================
// Internal Implementation State (`X86IntegratedGpu::Impl`)
// ============================================================================

struct ZeroCopyWeightEntry {
    uintptr_t          aligned_addr = 0;
    size_t             aligned_size = 0;
    cl_abi::cl_mem     buf          = nullptr;
    uint64_t           last_use     = 0;
};

struct X86IntegratedGpu::Impl {
    cl_abi::OpenClSymbols  cl;
    cl_abi::cl_platform_id platform = nullptr;
    cl_abi::cl_device_id   device   = nullptr;
    cl_abi::cl_context     context  = nullptr;
    cl_abi::cl_command_queue queue  = nullptr;
    cl_abi::cl_program     program  = nullptr;

    // Compiled type-specialized kernels
    cl_abi::cl_kernel k_f32     = nullptr; // 0
    cl_abi::cl_kernel k_f16     = nullptr; // 1
    cl_abi::cl_kernel k_q4_0    = nullptr; // 2
    cl_abi::cl_kernel k_q8_0    = nullptr; // 8
    cl_abi::cl_kernel k_q4_k    = nullptr; // 12
    cl_abi::cl_kernel k_q6_k    = nullptr; // 14
    cl_abi::cl_kernel k_iq2_xs  = nullptr; // 17
    cl_abi::cl_kernel k_iq3_xxs = nullptr; // 18
    cl_abi::cl_kernel k_bf16    = nullptr; // 30

    // Constant IQ grid lookup buffers (uploaded once: 6 KB total)
    cl_abi::cl_mem buf_iq2xs_grid  = nullptr;
    cl_abi::cl_mem buf_iq3xxs_grid = nullptr;
    cl_abi::cl_mem buf_ksigns64    = nullptr;

    // Persistent activation & output buffers (grown dynamically on demand)
    cl_abi::cl_mem buf_x       = nullptr;
    size_t         buf_x_cap   = 0;
    cl_abi::cl_mem buf_y       = nullptr;
    size_t         buf_y_cap   = 0;
    std::vector<float> host_y_staging;

    // Zero-copy 4096-byte aligned weight buffer cache (maps directly over mmap'd resident.bin / vision.bin!)
    static constexpr size_t MAX_CACHED_WEIGHT_BUFS = 768;
    std::unordered_map<uintptr_t, std::vector<ZeroCopyWeightEntry>> weight_cache;
    size_t   total_cached_entries = 0;
    uint64_t use_clock            = 0;

    bool in_flight = false;

    cl_abi::cl_kernel kernel_for_type(int32_t ggml_type) const noexcept {
        switch (ggml_type) {
            case 0:  return k_f32;
            case 1:  return k_f16;
            case 2:  return k_q4_0;
            case 8:  return k_q8_0;
            case 12: return k_q4_k;
            case 14: return k_q6_k;
            case 17: return k_iq2_xs;
            case 18: return k_iq3_xxs;
            case 30: return k_bf16;
            default: return nullptr;
        }
    }

    bool ensure_io_buffers(size_t x_bytes, size_t y_bytes) {
        using namespace cl_abi;
        if (x_bytes > buf_x_cap) {
            if (buf_x) { cl.ReleaseMemObject(buf_x); buf_x = nullptr; buf_x_cap = 0; }
            size_t new_cap = std::max<size_t>((x_bytes + 65535) & ~size_t(65535), 256 * 1024);
            cl_int err = CL_SUCCESS;
            buf_x = cl.CreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, new_cap, nullptr, &err);
            if (err != CL_SUCCESS || !buf_x) {
                buf_x = cl.CreateBuffer(context, CL_MEM_READ_ONLY, new_cap, nullptr, &err);
            }
            if (err != CL_SUCCESS || !buf_x) return false;
            buf_x_cap = new_cap;
        }
        if (y_bytes > buf_y_cap) {
            if (buf_y) { cl.ReleaseMemObject(buf_y); buf_y = nullptr; buf_y_cap = 0; }
            size_t new_cap = std::max<size_t>((y_bytes + 65535) & ~size_t(65535), 1024 * 1024);
            cl_int err = CL_SUCCESS;
            buf_y = cl.CreateBuffer(context, CL_MEM_WRITE_ONLY | CL_MEM_ALLOC_HOST_PTR, new_cap, nullptr, &err);
            if (err != CL_SUCCESS || !buf_y) {
                buf_y = cl.CreateBuffer(context, CL_MEM_WRITE_ONLY, new_cap, nullptr, &err);
            }
            if (err != CL_SUCCESS || !buf_y) return false;
            buf_y_cap = new_cap;
            host_y_staging.resize(new_cap / sizeof(float));
        }
        return true;
    }

    // Obtain a zero-copy CL_MEM_USE_HOST_PTR buffer covering `[ptr, ptr + nbytes)`.
    // Aligns start down to 4096-byte OS page boundary and size up to 4096-byte multiple
    // so Intel NEO Graphics binds the existing physical DDR pages with zero bounce copies.
    bool acquire_weight_buffer(const void* ptr, size_t nbytes, uint64_t max_alloc, cl_abi::cl_mem& out_buf, uint64_t& out_off) {
        using namespace cl_abi;
        if (!ptr || nbytes == 0) return false;
        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t aligned_addr = raw_addr & ~uintptr_t(4095);
        const size_t lead_pad = (size_t)(raw_addr - aligned_addr);
        const size_t aligned_size = (lead_pad + nbytes + 4095) & ~size_t(4095);
        if (max_alloc > 0 && aligned_size > max_alloc) {
            return false;
        }

        const uint64_t tick = ++use_clock;
        auto it = weight_cache.find(aligned_addr);
        if (it != weight_cache.end()) {
            for (auto& e : it->second) {
                if (e.aligned_size >= aligned_size && e.buf) {
                    e.last_use = tick;
                    out_buf = e.buf;
                    out_off = (uint64_t)lead_pad;
                    return true;
                }
            }
        }

        // Evict LRU entry if cache reaches cap
        if (total_cached_entries >= MAX_CACHED_WEIGHT_BUFS) {
            uintptr_t oldest_key = 0;
            size_t oldest_idx = 0;
            uint64_t oldest_tick = UINT64_MAX;
            for (auto& kv : weight_cache) {
                for (size_t i = 0; i < kv.second.size(); ++i) {
                    if (kv.second[i].last_use < oldest_tick) {
                        oldest_tick = kv.second[i].last_use;
                        oldest_key = kv.first;
                        oldest_idx = i;
                    }
                }
            }
            if (oldest_tick != UINT64_MAX) {
                auto& vec = weight_cache[oldest_key];
                if (vec[oldest_idx].buf) cl.ReleaseMemObject(vec[oldest_idx].buf);
                vec.erase(vec.begin() + (ptrdiff_t)oldest_idx);
                if (vec.empty()) weight_cache.erase(oldest_key);
                if (total_cached_entries > 0) --total_cached_entries;
            }
        }

        cl_int err = CL_SUCCESS;
        cl_mem mem = cl.CreateBuffer(
            context,
            CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR,
            aligned_size,
            reinterpret_cast<void*>(aligned_addr),
            &err);
        if ((err != CL_SUCCESS || !mem) && aligned_size <= 32 * 1024 * 1024) {
            err = CL_SUCCESS;
            mem = cl.CreateBuffer(
                context,
                CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                aligned_size,
                reinterpret_cast<void*>(aligned_addr),
                &err);
        }
        if (err != CL_SUCCESS || !mem) {
            return false;
        }

        weight_cache[aligned_addr].push_back(ZeroCopyWeightEntry{aligned_addr, aligned_size, mem, tick});
        ++total_cached_entries;
        out_buf = mem;
        out_off = (uint64_t)lead_pad;
        return true;
    }

    void evict_range(uintptr_t start_addr, size_t nbytes) {
        if (weight_cache.empty() || nbytes == 0) return;
        const uintptr_t end_addr = start_addr + nbytes;
        for (auto it = weight_cache.begin(); it != weight_cache.end(); ) {
            auto& vec = it->second;
            for (size_t i = 0; i < vec.size(); ) {
                const uintptr_t e_start = vec[i].aligned_addr;
                const uintptr_t e_end   = e_start + vec[i].aligned_size;
                if (e_start < end_addr && start_addr < e_end) {
                    if (vec[i].buf) cl.ReleaseMemObject(vec[i].buf);
                    vec.erase(vec.begin() + (ptrdiff_t)i);
                    if (total_cached_entries > 0) --total_cached_entries;
                } else {
                    ++i;
                }
            }
            if (vec.empty()) it = weight_cache.erase(it);
            else ++it;
        }
    }

    void release_all() {
        for (auto& kv : weight_cache) {
            for (auto& e : kv.second) {
                if (e.buf) cl.ReleaseMemObject(e.buf);
            }
        }
        weight_cache.clear();
        total_cached_entries = 0;

        auto rel_mem = [&](cl_abi::cl_mem& m) { if (m) { cl.ReleaseMemObject(m); m = nullptr; } };
        rel_mem(buf_x); buf_x_cap = 0;
        rel_mem(buf_y); buf_y_cap = 0;
        rel_mem(buf_iq2xs_grid);
        rel_mem(buf_iq3xxs_grid);
        rel_mem(buf_ksigns64);

        auto rel_kern = [&](cl_abi::cl_kernel& k) { if (k) { cl.ReleaseKernel(k); k = nullptr; } };
        rel_kern(k_f32);
        rel_kern(k_f16);
        rel_kern(k_q4_0);
        rel_kern(k_q8_0);
        rel_kern(k_q4_k);
        rel_kern(k_q6_k);
        rel_kern(k_iq2_xs);
        rel_kern(k_iq3_xxs);
        rel_kern(k_bf16);

        if (program) { cl.ReleaseProgram(program); program = nullptr; }
        if (queue)   { cl.ReleaseCommandQueue(queue); queue = nullptr; }
        if (context) { cl.ReleaseContext(context); context = nullptr; }
        device   = nullptr;
        platform = nullptr;
        cl.unload();
    }
};

// ============================================================================
// X86IntegratedGpu Lifecycle, Device Discovery & Auto-Calibration
// ============================================================================

X86IntegratedGpu& X86IntegratedGpu::instance() {
    static X86IntegratedGpu inst;
    return inst;
}

X86IntegratedGpu::X86IntegratedGpu() : impl_(new Impl()) {}

X86IntegratedGpu::~X86IntegratedGpu() {
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

static std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    }
    return s;
}

void X86IntegratedGpu::apply_env_defaults_locked() {
    if (env_parsed_) return;
    env_parsed_ = true;

    if (const char* env_m = std::getenv("MOECHER_IGPU"); env_m && env_m[0] != '\0') {
        std::string v = to_lower_ascii(env_m);
        if (v == "0" || v == "off" || v == "false" || v == "no" || v == "disable" || v == "disabled") {
            requested_mode_ = X86IgpuMode::OFF;
        } else if (v == "force" || v == "generic" || v == "all") {
            requested_mode_ = X86IgpuMode::FORCE;
        } else {
            requested_mode_ = X86IgpuMode::AUTO;
        }
    }
    if (const char* env_gen = std::getenv("MOECHER_IGPU_ALLOW_GENERIC_CL"); env_gen && std::atoi(env_gen) != 0) {
        if (requested_mode_ == X86IgpuMode::AUTO) requested_mode_ = X86IgpuMode::FORCE;
    }
    if (const char* env_r = std::getenv("MOECHER_IGPU_RATIO"); env_r && env_r[0] != '\0') {
        std::string v = to_lower_ascii(env_r);
        if (v == "auto") {
            requested_ratio_ = -1.0f;
        } else {
            float r = std::strtof(env_r, nullptr);
            if (std::isfinite(r) && r >= 0.0f) {
                requested_ratio_ = (r > 1.0f && r <= 100.0f) ? (r * 0.01f) : std::clamp(r, 0.0f, 1.0f);
            }
        }
    }
}

void X86IntegratedGpu::configure(X86IgpuMode mode, float fixed_ratio) {
    bool should_reinit = false;
    {
        std::lock_guard<std::mutex> lk(cfg_mtx_);
        apply_env_defaults_locked();
        if (requested_mode_ != mode) {
            requested_mode_ = mode;
            should_reinit = initialized_.load(std::memory_order_relaxed);
        }
        requested_ratio_ = (fixed_ratio < 0.0f) ? -1.0f : std::clamp(fixed_ratio, 0.0f, 1.0f);
        if (requested_ratio_ >= 0.0f && active_.load(std::memory_order_relaxed)) {
            split_ratio_.store(requested_ratio_, std::memory_order_relaxed);
            info_.split_ratio = requested_ratio_;
        }
    }
    if (should_reinit) {
        shutdown();
        if (mode != X86IgpuMode::OFF) {
            (void)init();
        }
    }
}

void X86IntegratedGpu::set_split_ratio(float ratio) {
    std::lock_guard<std::mutex> lk(cfg_mtx_);
    float clamped = std::clamp(ratio, 0.0f, 1.0f);
    requested_ratio_ = clamped;
    split_ratio_.store(clamped, std::memory_order_relaxed);
    info_.split_ratio = clamped;
}

void X86IntegratedGpu::shutdown() {
    std::lock_guard<std::mutex> dlk(dispatch_mtx_);
    std::lock_guard<std::mutex> clk(cfg_mtx_);
    active_.store(false, std::memory_order_relaxed);
    initialized_.store(false, std::memory_order_relaxed);
    split_ratio_.store(0.0f, std::memory_order_relaxed);
    if (impl_) impl_->release_all();
    info_.active = false;
}

static std::string query_cl_string(cl_abi::OpenClSymbols& cl, cl_abi::cl_device_id dev, cl_abi::cl_device_info param) {
    size_t sz = 0;
    if (cl.GetDeviceInfo(dev, param, 0, nullptr, &sz) != cl_abi::CL_SUCCESS || sz == 0) return "";
    std::string out(sz, '\0');
    if (cl.GetDeviceInfo(dev, param, sz, out.data(), nullptr) != cl_abi::CL_SUCCESS) return "";
    while (!out.empty() && (out.back() == '\0' || out.back() == ' ' || out.back() == '\n' || out.back() == '\r')) {
        out.pop_back();
    }
    return out;
}

bool X86IntegratedGpu::init() {
    std::lock_guard<std::mutex> dlk(dispatch_mtx_);
    std::lock_guard<std::mutex> clk(cfg_mtx_);
    apply_env_defaults_locked();

    if (initialized_.load(std::memory_order_relaxed)) {
        return active_.load(std::memory_order_relaxed);
    }
    initialized_.store(true, std::memory_order_relaxed);
    info_ = X86IgpuInfo{};

    if (requested_mode_ == X86IgpuMode::OFF) {
        info_.status_message = "Disabled (Pure CPU mode)";
        return false;
    }

    const bool allow_generic = (requested_mode_ == X86IgpuMode::FORCE) ||
                               (std::getenv("MOECHER_IGPU_ALLOW_GENERIC_CL") &&
                                std::atoi(std::getenv("MOECHER_IGPU_ALLOW_GENERIC_CL")) != 0);

    if (!impl_->cl.load()) {
        info_.status_message = "OpenCL runtime library (libOpenCL.so.1) not found; install 'sudo apt install intel-opencl-icd ocl-icd-libopencl1' to enable Intel UHD iGPU acceleration";
        LOG_INFO("[iGPU] %s. Running pure-CPU execution.", info_.status_message.c_str());
        return false;
    }

    using namespace cl_abi;
    cl_uint n_plats = 0;
    if (impl_->cl.GetPlatformIDs(0, nullptr, &n_plats) != CL_SUCCESS || n_plats == 0) {
        info_.status_message = "No OpenCL ICD platforms registered (install 'intel-opencl-icd' on Ubuntu/Debian for Intel UHD Graphics)";
        LOG_INFO("[iGPU] %s. Running pure-CPU execution.", info_.status_message.c_str());
        impl_->release_all();
        return false;
    }

    std::vector<cl_platform_id> plats(n_plats);
    impl_->cl.GetPlatformIDs(n_plats, plats.data(), nullptr);

    struct CandidateGpu {
        cl_platform_id     plat = nullptr;
        cl_device_id       dev  = nullptr;
        X86IgpuVendor      vendor = X86IgpuVendor::OTHER;
        X86IgpuArchProfile profile = X86IgpuArchProfile::DISABLED;
        std::string        name;
        std::string        vendor_str;
        std::string        driver_ver;
        std::string        cl_ver;
        std::string        exts;
        uint32_t           vendor_id = 0;
        uint32_t           cus = 0;
        uint32_t           clock_mhz = 0;
        uint64_t           gmem = 0;
        uint64_t           max_alloc = 0;
        bool               unified = false;
        int                score = -1;
    };

    CandidateGpu best{};
    std::string skipped_non_uhd_name;

    for (cl_platform_id pid : plats) {
        cl_uint n_devs = 0;
        if (impl_->cl.GetDeviceIDs(pid, CL_DEVICE_TYPE_GPU, 0, nullptr, &n_devs) != CL_SUCCESS || n_devs == 0) {
            continue;
        }
        std::vector<cl_device_id> devs(n_devs);
        if (impl_->cl.GetDeviceIDs(pid, CL_DEVICE_TYPE_GPU, n_devs, devs.data(), nullptr) != CL_SUCCESS) {
            continue;
        }
        for (cl_device_id did : devs) {
            CandidateGpu c{};
            c.plat       = pid;
            c.dev        = did;
            c.name       = query_cl_string(impl_->cl, did, CL_DEVICE_NAME);
            c.vendor_str = query_cl_string(impl_->cl, did, CL_DEVICE_VENDOR);
            c.driver_ver = query_cl_string(impl_->cl, did, CL_DRIVER_VERSION);
            c.cl_ver     = query_cl_string(impl_->cl, did, CL_DEVICE_VERSION);
            c.exts       = query_cl_string(impl_->cl, did, CL_DEVICE_EXTENSIONS);

            cl_uint vid = 0, cus = 0, clk_mhz = 0;
            cl_ulong gmem = 0, max_al = 0;
            cl_bool um = CL_FALSE;
            impl_->cl.GetDeviceInfo(did, CL_DEVICE_VENDOR_ID,         sizeof(vid),     &vid,     nullptr);
            impl_->cl.GetDeviceInfo(did, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus),     &cus,     nullptr);
            impl_->cl.GetDeviceInfo(did, CL_DEVICE_MAX_CLOCK_FREQ,    sizeof(clk_mhz), &clk_mhz, nullptr);
            impl_->cl.GetDeviceInfo(did, CL_DEVICE_GLOBAL_MEM_SIZE,   sizeof(gmem),    &gmem,    nullptr);
            impl_->cl.GetDeviceInfo(did, CL_DEVICE_MAX_MEM_ALLOC,     sizeof(max_al),  &max_al,  nullptr);
            impl_->cl.GetDeviceInfo(did, CL_DEVICE_HOST_UNIFIED_MEM,  sizeof(um),      &um,      nullptr);

            c.vendor_id = vid;
            c.cus       = std::max<uint32_t>(1, cus);
            c.clock_mhz = clk_mhz;
            c.gmem      = gmem;
            c.max_alloc = max_al;
            c.unified   = (um == CL_TRUE);

            std::string low_name   = to_lower_ascii(c.name);
            std::string low_vendor = to_lower_ascii(c.vendor_str);
            const bool is_intel = (vid == 0x8086u) || (low_vendor.find("intel") != std::string::npos) || (low_name.find("intel") != std::string::npos);
            const bool is_amd   = (vid == 0x1002u) || (low_vendor.find("advanced micro devices") != std::string::npos) || (low_name.find("radeon") != std::string::npos);
            const bool is_discrete_arc = is_intel && !c.unified && (low_name.find("arc") != std::string::npos);
            const bool is_intel_uhd_or_igpu = is_intel && (c.unified || low_name.find("uhd") != std::string::npos || low_name.find("hd graphics") != std::string::npos || !is_discrete_arc);

            if (is_intel) {
                c.vendor = X86IgpuVendor::INTEL;
                if (is_intel_uhd_or_igpu) {
                    c.profile = X86IgpuArchProfile::INTEL_UHD_XELP;
                    // Prefer explicitly branded Intel UHD integrated devices first
                    c.score = 1000 + (low_name.find("uhd") != std::string::npos ? 200 : 0) + (c.unified ? 100 : 0) + (int)c.cus;
                } else if (allow_generic) {
                    c.profile = X86IgpuArchProfile::INTEL_IRIS_XE_ARC;
                    c.score = 600 + (int)c.cus;
                } else {
                    skipped_non_uhd_name = c.name;
                }
            } else if (is_amd) {
                c.vendor = X86IgpuVendor::AMD;
                if (allow_generic) {
                    c.profile = X86IgpuArchProfile::AMD_RADEON_IGPU;
                    c.score = 500 + (int)c.cus;
                } else {
                    skipped_non_uhd_name = c.name + " (AMD iGPU profile planned for upcoming release)";
                }
            } else if (allow_generic) {
                c.vendor = X86IgpuVendor::OTHER;
                c.profile = X86IgpuArchProfile::GENERIC_CL_TEST;
                c.score = 100 + (int)c.cus;
            } else {
                skipped_non_uhd_name = c.name;
            }

            if (c.score > best.score) {
                best = c;
            }
        }
    }

    if (best.score < 0 || !best.dev) {
        if (!skipped_non_uhd_name.empty()) {
            info_.status_message = "Detected GPU '" + skipped_non_uhd_name + "', but only Intel UHD integrated GPU acceleration is enabled in this x86 release";
        } else {
            info_.status_message = "No Intel UHD integrated GPU detected across OpenCL platforms";
        }
        LOG_INFO("[iGPU] %s. Running pure-CPU execution.", info_.status_message.c_str());
        impl_->release_all();
        return false;
    }

    info_.available           = true;
    info_.vendor              = best.vendor;
    info_.profile             = best.profile;
    info_.device_name         = best.name;
    info_.vendor_name         = best.vendor_str;
    info_.driver_version      = best.driver_ver;
    info_.opencl_version      = best.cl_ver;
    info_.vendor_id           = best.vendor_id;
    info_.compute_units       = best.cus;
    info_.max_clock_mhz       = best.clock_mhz;
    info_.global_mem_bytes    = best.gmem;
    info_.max_alloc_bytes     = best.max_alloc;
    info_.unified_memory      = best.unified;
    info_.has_intel_subgroups = (best.exts.find("cl_intel_subgroups") != std::string::npos);
    info_.has_fp16            = (best.exts.find("cl_khr_fp16") != std::string::npos);
    info_.has_dp4a            = (best.exts.find("cl_khr_integer_dot_product") != std::string::npos);

    impl_->platform = best.plat;
    impl_->device   = best.dev;

    cl_int err = CL_SUCCESS;
    impl_->context = impl_->cl.CreateContext(nullptr, 1, &impl_->device, nullptr, nullptr, &err);
    if (err != CL_SUCCESS || !impl_->context) {
        info_.status_message = "clCreateContext failed (err=" + std::to_string(err) + ")";
        LOG_WARN("[iGPU] %s; falling back to pure CPU.", info_.status_message.c_str());
        impl_->release_all();
        return false;
    }

    if (impl_->cl.CreateCommandQueueWithProperties) {
        const uint64_t props[1] = {0};
        impl_->queue = impl_->cl.CreateCommandQueueWithProperties(impl_->context, impl_->device, props, &err);
    }
    if (!impl_->queue && impl_->cl.CreateCommandQueue) {
        impl_->queue = impl_->cl.CreateCommandQueue(impl_->context, impl_->device, 0, &err);
    }
    if (err != CL_SUCCESS || !impl_->queue) {
        info_.status_message = "clCreateCommandQueue failed (err=" + std::to_string(err) + ")";
        LOG_WARN("[iGPU] %s; falling back to pure CPU.", info_.status_message.c_str());
        impl_->release_all();
        return false;
    }

    // Compile OpenCL kernel suite (try Intel Xe-LP subgroup + DP4A hardware extensions first, with automatic baseline fallback)
    auto try_build_program = [&](const std::string& build_opts, std::string& out_log) -> bool {
        cl_int cerr = CL_SUCCESS;
        cl_program prog = impl_->cl.CreateProgramWithSource(
            impl_->context,
            (cl_uint)kX86IgpuOpenClSourceChunkCount,
            const_cast<const char**>(kX86IgpuOpenClSourceChunks),
            nullptr,
            &cerr);
        if (cerr != CL_SUCCESS || !prog) return false;
        cerr = impl_->cl.BuildProgram(prog, 1, &impl_->device, build_opts.c_str(), nullptr, nullptr);
        if (cerr != CL_SUCCESS) {
            size_t log_sz = 0;
            impl_->cl.GetProgramBuildInfo(prog, impl_->device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
            if (log_sz > 1) {
                out_log.resize(log_sz);
                impl_->cl.GetProgramBuildInfo(prog, impl_->device, CL_PROGRAM_BUILD_LOG, log_sz, out_log.data(), nullptr);
            }
            impl_->cl.ReleaseProgram(prog);
            return false;
        }
        impl_->program = prog;
        return true;
    };

    std::string fast_opts = "-cl-mad-enable -cl-fast-relaxed-math";
    if (info_.vendor == X86IgpuVendor::INTEL) {
        if (info_.has_intel_subgroups) fast_opts += " -DMOECHER_INTEL_SUBGROUPS=1";
        if (info_.has_dp4a)            fast_opts += " -DMOECHER_CL_DP4A=1";
    }
    std::string build_log;
    if (!try_build_program(fast_opts, build_log)) {
        info_.has_intel_subgroups = false;
        info_.has_dp4a = false;
        build_log.clear();
        if (!try_build_program("-cl-mad-enable", build_log)) {
            info_.status_message = "OpenCL kernel compilation failed: " + build_log;
            LOG_WARN("[iGPU] %s", info_.status_message.c_str());
            impl_->release_all();
            return false;
        }
    }

    auto make_k = [&](const char* kname) -> cl_kernel {
        cl_int kerr = CL_SUCCESS;
        cl_kernel k = impl_->cl.CreateKernel(impl_->program, kname, &kerr);
        return (kerr == CL_SUCCESS) ? k : nullptr;
    };

    impl_->k_f32     = make_k("igpu_gemm_f32");
    impl_->k_f16     = make_k("igpu_gemm_f16");
    impl_->k_q4_0    = make_k("igpu_gemm_q4_0");
    impl_->k_q8_0    = make_k("igpu_gemm_q8_0");
    impl_->k_q4_k    = make_k("igpu_gemm_q4_k");
    impl_->k_q6_k    = make_k("igpu_gemm_q6_k");
    impl_->k_iq2_xs  = make_k("igpu_gemm_iq2_xs");
    impl_->k_iq3_xxs = make_k("igpu_gemm_iq3_xxs");
    impl_->k_bf16    = make_k("igpu_gemm_bf16");

    if (!impl_->k_f32 || !impl_->k_bf16 || !impl_->k_q8_0 || !impl_->k_q4_0 ||
        !impl_->k_q4_k || !impl_->k_q6_k || !impl_->k_iq2_xs || !impl_->k_iq3_xxs || !impl_->k_f16) {
        info_.status_message = "Failed to resolve one or more compiled iGPU OpenCL kernels";
        LOG_WARN("[iGPU] %s; falling back to pure CPU.", info_.status_message.c_str());
        impl_->release_all();
        return false;
    }

    // Upload immutable IQ2_XS / IQ3_XXS quantization grid tables once (6 KB total)
    using namespace moecher::cpu_moe::ggml_host;
    cl_int gerr0 = CL_SUCCESS, gerr1 = CL_SUCCESS, gerr2 = CL_SUCCESS;
    impl_->buf_iq2xs_grid  = impl_->cl.CreateBuffer(impl_->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                                    sizeof(iq2xs_grid), const_cast<uint64_t*>(iq2xs_grid), &gerr0);
    impl_->buf_iq3xxs_grid = impl_->cl.CreateBuffer(impl_->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                                    sizeof(iq3xxs_grid), const_cast<uint32_t*>(iq3xxs_grid), &gerr1);
    impl_->buf_ksigns64    = impl_->cl.CreateBuffer(impl_->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                                    sizeof(ksigns64), const_cast<uint64_t*>(ksigns64), &gerr2);
    if (gerr0 != CL_SUCCESS || gerr1 != CL_SUCCESS || gerr2 != CL_SUCCESS ||
        !impl_->buf_iq2xs_grid || !impl_->buf_iq3xxs_grid || !impl_->buf_ksigns64) {
        info_.status_message = "Failed to upload IQ grid lookup tables to iGPU";
        LOG_WARN("[iGPU] %s; falling back to pure CPU.", info_.status_message.c_str());
        impl_->release_all();
        return false;
    }

    active_.store(true, std::memory_order_relaxed);
    info_.active = true;

    if (requested_ratio_ >= 0.0f) {
        split_ratio_.store(requested_ratio_, std::memory_order_relaxed);
        info_.split_ratio = requested_ratio_;
    } else {
        calibrate_split_ratio_locked();
    }

    info_.status_message = "Active (" + info_.device_name + ", " + std::to_string(info_.compute_units) + " EUs/CUs, " +
                           std::to_string((int)std::llround(info_.split_ratio * 100.0f)) + "% async iGPU split)";
    LOG_INFO("[iGPU] Enabled x86 Integrated GPU Co-Execution: %s (%u EUs/CUs @ %u MHz, UnifiedRAM=%s, IntelSubgroups=%s, DP4A=%s) | Split=%.1f%% iGPU / %.1f%% CPU",
             info_.device_name.c_str(),
             info_.compute_units,
             info_.max_clock_mhz,
             info_.unified_memory ? "YES" : "NO",
             info_.has_intel_subgroups ? "YES" : "NO",
             info_.has_dp4a ? "YES" : "NO",
             info_.split_ratio * 100.0f,
             (1.0f - info_.split_ratio) * 100.0f);
    return true;
}

void X86IntegratedGpu::calibrate_split_ratio_locked() {
    // Fast ~15ms micro-benchmark on a representative Q8_0 [N=1024, K=2048] x Q8_1 [M=16, K=2048] tile
    constexpr int M = 16;
    constexpr int N = 1024;
    constexpr int K = 2048;
    constexpr int NB = K / 32;
    const size_t w_rb = (size_t)NB * 34;
    const size_t w_bytes = (size_t)N * w_rb;

    void* w_aligned = nullptr;
#if defined(_WIN32)
    w_aligned = _aligned_malloc((w_bytes + 4095) & ~size_t(4095), 4096);
#else
    if (posix_memalign(&w_aligned, 4096, (w_bytes + 4095) & ~size_t(4095)) != 0) w_aligned = nullptr;
#endif
    if (!w_aligned) {
        split_ratio_.store(0.22f, std::memory_order_relaxed);
        info_.split_ratio = 0.22f;
        return;
    }
    std::memset(w_aligned, 0x01, w_bytes);
    std::vector<moecher::cpu_moe::block_q8_1> x_q8((size_t)M * NB);
    std::memset(x_q8.data(), 0x01, x_q8.size() * sizeof(moecher::cpu_moe::block_q8_1));
    std::vector<float> y_tmp((size_t)M * N, 0.0f);

    // 1. Time iGPU (1 warmup + 2 timed runs)
    double igpu_sec = 0.0;
    bool igpu_ok = false;
    {
        cl_abi::cl_mem w_buf = nullptr;
        uint64_t w_off = 0;
        const size_t x_bytes = (size_t)M * NB * 36;
        const size_t y_bytes = (size_t)M * N * sizeof(float);
        if (impl_->ensure_io_buffers(x_bytes, y_bytes) &&
            impl_->acquire_weight_buffer(w_aligned, w_bytes, info_.max_alloc_bytes, w_buf, w_off)) {
            auto launch_once = [&]() -> bool {
                using namespace cl_abi;
                if (impl_->cl.EnqueueWriteBuffer(impl_->queue, impl_->buf_x, CL_FALSE, 0, x_bytes, x_q8.data(), 0, nullptr, nullptr) != CL_SUCCESS) return false;
                uint64_t rb64 = (uint64_t)w_rb;
                int n_rows = N, k_arg = K, m_arg = M;
                impl_->cl.SetKernelArg(impl_->k_q8_0, 0, sizeof(cl_mem), &w_buf);
                impl_->cl.SetKernelArg(impl_->k_q8_0, 1, sizeof(uint64_t), &w_off);
                impl_->cl.SetKernelArg(impl_->k_q8_0, 2, sizeof(uint64_t), &rb64);
                impl_->cl.SetKernelArg(impl_->k_q8_0, 3, sizeof(cl_mem), &impl_->buf_x);
                impl_->cl.SetKernelArg(impl_->k_q8_0, 4, sizeof(cl_mem), &impl_->buf_y);
                impl_->cl.SetKernelArg(impl_->k_q8_0, 5, sizeof(int), &n_rows);
                impl_->cl.SetKernelArg(impl_->k_q8_0, 6, sizeof(int), &k_arg);
                impl_->cl.SetKernelArg(impl_->k_q8_0, 7, sizeof(int), &m_arg);
                const size_t lws[2] = {16, 4};
                const size_t gws[2] = {(size_t)((N + 3) / 4) * 16, (size_t)((M + 3) / 4) * 4};
                if (impl_->cl.EnqueueNDRangeKernel(impl_->queue, impl_->k_q8_0, 2, nullptr, gws, lws, 0, nullptr, nullptr) != CL_SUCCESS) return false;
                if (impl_->cl.EnqueueReadBuffer(impl_->queue, impl_->buf_y, CL_TRUE, 0, y_bytes, y_tmp.data(), 0, nullptr, nullptr) != CL_SUCCESS) return false;
                return true;
            };
            if (launch_once()) {
                auto t0 = std::chrono::steady_clock::now();
                igpu_ok = launch_once() && launch_once();
                auto t1 = std::chrono::steady_clock::now();
                igpu_sec = std::chrono::duration<double>(t1 - t0).count() * 0.5;
            }
        }
        impl_->evict_range(reinterpret_cast<uintptr_t>(w_aligned), w_bytes);
    }

    // 2. Time CPU pool across the same [M=16, N=1024, K=2048] Q8_0 workload
    double cpu_sec = 0.0;
    {
        auto& pool = moecher::cpu_moe::CpuMoEExpertPool::instance();
        moecher::cpu_moe::CpuPackedQ8Arena arena;
        arena.prepare(M, NB);
        for (int m = 0; m < M; ++m) {
            moecher::cpu_moe::pack_q8_vec_avx2(x_q8.data() + (size_t)m * NB, K, arena.blk_base + (size_t)m * NB);
        }
        std::vector<const moecher::cpu_moe::block_q8_1*> rx_ptrs(M);
        for (int m = 0; m < M; ++m) rx_ptrs[m] = x_q8.data() + (size_t)m * NB;

        struct CalibCtx {
            const uint8_t* W;
            size_t rb;
            const moecher::cpu_moe::CpuPackedQ8Blk* const* views;
            const moecher::cpu_moe::block_q8_1* const* rx;
            float* Y;
            int N, K, M;
            bool vnni;
        } ctx{static_cast<const uint8_t*>(w_aligned), w_rb, arena.views.data(), rx_ptrs.data(), y_tmp.data(), N, K, M, pool.has_avx_vnni()};

        auto run_cpu_once = [&]() {
            const int chunks = (N + 31) / 32;
            pool.parallel_for(chunks, [](int cid, void* p) {
                auto* c = static_cast<CalibCtx*>(p);
                const int r0 = cid * 32;
                const int r1 = std::min(c->N, r0 + 32);
                float dots[16];
                for (int r = r0; r < r1; ++r) {
                    const uint8_t* wr = c->W + (size_t)r * c->rb;
#if MOECHER_ENABLE_AVXVNNI_DISPATCH
                    if (c->vnni) {
                        moecher::cpu_moe::cpu_mmvq_row_dot_multi_avxvnni(8, wr, c->views, c->rx, c->K, c->M, dots);
                    } else
#endif
                    {
                        moecher::cpu_moe::cpu_mmvq_row_dot_multi_avx2(8, wr, c->views, c->rx, c->K, c->M, dots);
                    }
                    for (int m = 0; m < c->M; ++m) c->Y[(size_t)m * c->N + r] = dots[m];
                }
            }, &ctx);
        };
        run_cpu_once();
        auto t0 = std::chrono::steady_clock::now();
        run_cpu_once();
        run_cpu_once();
        auto t1 = std::chrono::steady_clock::now();
        cpu_sec = std::chrono::duration<double>(t1 - t0).count() * 0.5;
    }

#if defined(_WIN32)
    _aligned_free(w_aligned);
#else
    std::free(w_aligned);
#endif

    const double ops = 2.0 * (double)M * (double)N * (double)K;
    info_.calibrated_igpu_gops = (igpu_ok && igpu_sec > 1e-7) ? (ops / igpu_sec / 1e9) : 0.0;
    info_.calibrated_cpu_gops  = (cpu_sec > 1e-7) ? (ops / cpu_sec / 1e9) : 0.0;

    float ratio = 0.20f;
    if (info_.calibrated_igpu_gops > 0.0 && info_.calibrated_cpu_gops > 0.0) {
        // Apply 0.88 shared-memory-bus contention damping factor so unified DDR5 IMC bandwidth stays balanced
        double raw = (0.88 * info_.calibrated_igpu_gops) / (info_.calibrated_cpu_gops + 0.88 * info_.calibrated_igpu_gops);
        ratio = (float)std::clamp(raw, 0.08, 0.60);
    }
    split_ratio_.store(ratio, std::memory_order_relaxed);
    info_.split_ratio = ratio;
}

bool X86IntegratedGpu::supports_ggml_type(int32_t ggml_type, int K) const noexcept {
    if (!active_.load(std::memory_order_relaxed) || K <= 0) return false;
    switch (ggml_type) {
        case 0:  // F32
        case 1:  // F16
        case 30: // BF16
            return true;
        case 2:  // Q4_0
        case 8:  // Q8_0
            return (K % 32) == 0;
        case 12: // Q4_K
        case 14: // Q6_K
        case 17: // IQ2_XS
        case 18: // IQ3_XXS
            return (K % 256) == 0;
        default:
            return false;
    }
}

int X86IntegratedGpu::plan_split_rows(int32_t ggml_type, int M, int N, int K) const noexcept {
    if (!supports_ggml_type(ggml_type, K) || M <= 0 || N <= 0) return 0;
    const float r = split_ratio_.load(std::memory_order_relaxed);
    if (r <= 0.001f) return 0;

    // 100% Full Offload mode (e.g. --igpu-ratio 1.0 or test verification)
    if (r >= 0.999f) {
        return N;
    }

    // Hybrid Co-Execution Amortization Gate:
    // Only split across iGPU + CPU when matrix MAC volume amortizes ~15 us queue submit/sync latency
    // (Triggers automatically on 248K LM Head even at M=1 decode [508M MACs], all M>=4 prefill GEMMs, & ViT M=576!)
    const int64_t macs = (int64_t)M * (int64_t)N * (int64_t)K;
    constexpr int64_t MIN_HYBRID_MACS = 24LL * 1024LL * 1024LL; // ~25M MACs
    if (macs < MIN_HYBRID_MACS || N < 128) {
        return 0;
    }

    // Round iGPU slice to a 64-row (256-byte FP32 output = 4 cachelines) boundary for clean SIMD16 & cache alignment
    int target = (int)std::llround((double)N * (double)r);
    target = ((target + 31) / 64) * 64;
    target = std::clamp(target, 64, N);
    if (N - target < 64) {
        target = N - 64;
    }
    return (target >= 64) ? target : 0;
}

bool X86IntegratedGpu::submit_project_rows_async(
    std::unique_lock<std::mutex>& out_lock,
    int32_t ggml_type,
    const void* W_base,
    int row_start,
    int n_rows,
    size_t row_bytes,
    const float* X_f32,
    const void* X_q8_1,
    int M,
    int K)
{
    if (!active_.load(std::memory_order_relaxed) || n_rows <= 0 || M <= 0 || K <= 0 || !W_base || row_bytes == 0) {
        return false;
    }
    std::unique_lock<std::mutex> lk(dispatch_mtx_, std::try_to_lock);
    if (!lk.owns_lock() || !impl_ || !impl_->queue) {
        return false;
    }

    using namespace cl_abi;
    cl_kernel kern = impl_->kernel_for_type(ggml_type);
    if (!kern) return false;

    const bool is_dense = (ggml_type == 0 || ggml_type == 1 || ggml_type == 30);
    const void* x_host  = is_dense ? static_cast<const void*>(X_f32) : X_q8_1;
    if (!x_host) return false;

    const size_t x_bytes = is_dense
        ? ((size_t)M * (size_t)K * sizeof(float))
        : ((size_t)M * (size_t)(K / 32) * 36);
    const size_t y_bytes = (size_t)M * (size_t)n_rows * sizeof(float);

    if (!impl_->ensure_io_buffers(x_bytes, y_bytes)) {
        return false;
    }

    const uint8_t* w_slice_ptr = static_cast<const uint8_t*>(W_base) + (size_t)row_start * row_bytes;
    const size_t   w_slice_bytes = (size_t)n_rows * row_bytes;
    cl_mem w_buf = nullptr;
    uint64_t w_off = 0;
    if (!impl_->acquire_weight_buffer(w_slice_ptr, w_slice_bytes, info_.max_alloc_bytes, w_buf, w_off)) {
        return false;
    }

    // Non-blocking activation upload into in-order hardware queue
    if (impl_->cl.EnqueueWriteBuffer(impl_->queue, impl_->buf_x, CL_FALSE, 0, x_bytes, x_host, 0, nullptr, nullptr) != CL_SUCCESS) {
        return false;
    }

    const uint64_t rb64 = (uint64_t)row_bytes;
    cl_int err = CL_SUCCESS;
    err |= impl_->cl.SetKernelArg(kern, 0, sizeof(cl_mem),   &w_buf);
    err |= impl_->cl.SetKernelArg(kern, 1, sizeof(uint64_t), &w_off);
    err |= impl_->cl.SetKernelArg(kern, 2, sizeof(uint64_t), &rb64);
    err |= impl_->cl.SetKernelArg(kern, 3, sizeof(cl_mem),   &impl_->buf_x);
    err |= impl_->cl.SetKernelArg(kern, 4, sizeof(cl_mem),   &impl_->buf_y);
    err |= impl_->cl.SetKernelArg(kern, 5, sizeof(int),      &n_rows);
    err |= impl_->cl.SetKernelArg(kern, 6, sizeof(int),      &K);
    err |= impl_->cl.SetKernelArg(kern, 7, sizeof(int),      &M);
    if (ggml_type == 17) {
        err |= impl_->cl.SetKernelArg(kern, 8, sizeof(cl_mem), &impl_->buf_iq2xs_grid);
        err |= impl_->cl.SetKernelArg(kern, 9, sizeof(cl_mem), &impl_->buf_ksigns64);
    } else if (ggml_type == 18) {
        err |= impl_->cl.SetKernelArg(kern, 8, sizeof(cl_mem), &impl_->buf_iq3xxs_grid);
        err |= impl_->cl.SetKernelArg(kern, 9, sizeof(cl_mem), &impl_->buf_ksigns64);
    }
    if (err != CL_SUCCESS) return false;

    const size_t lws[2] = {16, 4};
    const size_t gws[2] = {(size_t)((n_rows + 3) / 4) * 16, (size_t)((M + 3) / 4) * 4};
    if (impl_->cl.EnqueueNDRangeKernel(impl_->queue, kern, 2, nullptr, gws, lws, 0, nullptr, nullptr) != CL_SUCCESS) {
        return false;
    }

    // Flush command buffer to the Intel UHD hardware ring immediately so EU execution overlaps CPU AVX-VNNI threads
    if (impl_->cl.Flush) {
        impl_->cl.Flush(impl_->queue);
    }

    impl_->in_flight = true;
    dispatched_calls_.fetch_add(1, std::memory_order_relaxed);
    dispatched_rows_.fetch_add((uint64_t)n_rows * (uint64_t)M, std::memory_order_relaxed);
    out_lock = std::move(lk);
    return true;
}

void X86IntegratedGpu::wait_and_commit_rows(
    std::unique_lock<std::mutex>& held_lock,
    float* Y,
    int row_start,
    int n_rows,
    int ld_y,
    int M,
    bool accum,
    float alpha)
{
    if (!held_lock.owns_lock() || !impl_ || !impl_->in_flight) {
        return;
    }
    using namespace cl_abi;
    const size_t n_elems = (size_t)M * (size_t)n_rows;
    const size_t y_bytes = n_elems * sizeof(float);
    if (impl_->host_y_staging.size() < n_elems) {
        impl_->host_y_staging.resize(n_elems);
    }

    const cl_int rerr = impl_->cl.EnqueueReadBuffer(
        impl_->queue,
        impl_->buf_y,
        CL_TRUE,
        0,
        y_bytes,
        impl_->host_y_staging.data(),
        0,
        nullptr,
        nullptr);
    impl_->in_flight = false;

    if (rerr == CL_SUCCESS && Y != nullptr) {
        const float* src = impl_->host_y_staging.data();
        if (!accum && alpha == 1.0f) {
            for (int m = 0; m < M; ++m) {
                std::memcpy(
                    Y + (size_t)m * (size_t)ld_y + (size_t)row_start,
                    src + (size_t)m * (size_t)n_rows,
                    (size_t)n_rows * sizeof(float));
            }
        } else if (!accum) {
            for (int m = 0; m < M; ++m) {
                float* dst_row = Y + (size_t)m * (size_t)ld_y + (size_t)row_start;
                const float* src_row = src + (size_t)m * (size_t)n_rows;
                for (int r = 0; r < n_rows; ++r) {
                    dst_row[r] = alpha * src_row[r];
                }
            }
        } else {
            for (int m = 0; m < M; ++m) {
                float* dst_row = Y + (size_t)m * (size_t)ld_y + (size_t)row_start;
                const float* src_row = src + (size_t)m * (size_t)n_rows;
                for (int r = 0; r < n_rows; ++r) {
                    dst_row[r] += alpha * src_row[r];
                }
            }
        }
    }

    held_lock.unlock();
}

void X86IntegratedGpu::notify_host_free(const void* ptr, size_t bytes) {
    if (!ptr || bytes == 0 || !initialized_.load(std::memory_order_relaxed)) {
        return;
    }
    std::lock_guard<std::mutex> dlk(dispatch_mtx_);
    if (impl_) {
        impl_->evict_range(reinterpret_cast<uintptr_t>(ptr), bytes);
    }
}

X86IgpuInfo X86IntegratedGpu::get_info() const {
    std::lock_guard<std::mutex> clk(cfg_mtx_);
    X86IgpuInfo snap = info_;
    snap.active           = active_.load(std::memory_order_relaxed);
    snap.split_ratio      = split_ratio_.load(std::memory_order_relaxed);
    snap.dispatched_calls = dispatched_calls_.load(std::memory_order_relaxed);
    snap.dispatched_rows  = dispatched_rows_.load(std::memory_order_relaxed);
    return snap;
}

std::string X86IntegratedGpu::short_badge() const {
    if (!active_.load(std::memory_order_relaxed)) return "";
    std::lock_guard<std::mutex> clk(cfg_mtx_);
    int pct = (int)std::llround(split_ratio_.load(std::memory_order_relaxed) * 100.0f);
    return " + " + info_.device_name + " (" + std::to_string(info_.compute_units) + " EU, " + std::to_string(pct) + "% iGPU split)";
}

} // namespace x86_igpu
} // namespace moecher
