#pragma once

// ============================================================================
// Modular x86 Integrated GPU (iGPU) Co-Execution Subsystem (`USE_CPU`)
// ============================================================================
// Designed as an optional zero-dependency runtime accelerator inside the x86
// platform (`-DUSE_CPU=ON`):
//   - Dynamically loads OpenCL (`libOpenCL.so.1` / `OpenCL.dll`) via `dlopen`
//     with zero build-time SDK requirements and graceful pure-CPU fallback.
//   - Current active hardware profile: **Intel UHD Integrated Graphics**
//     (Xe-LP / Gen12 / Gen9.5-Gen11 unified-memory iGPUs, e.g. i9-13950HX 32 EU).
//   - Extensible vendor/profile enum architecture prepared for upcoming
//     AMD Radeon iGPUs (`0x1002`) and Intel Iris Xe / Arc GPUs (`0x8086`).
//   - Uses 4096-byte page-aligned zero-copy `CL_MEM_USE_HOST_PTR` views over
//     `mmap`'d model weights (`0 MB` duplicate weight RAM) + auto-calibrated
//     asynchronous N-row co-execution alongside AVX-VNNI / AVX2 CPU threads.
// ============================================================================

#include <cstdint>
#include <cstddef>
#include <string>
#include <mutex>
#include <atomic>

namespace moecher {
namespace x86_igpu {

enum class X86IgpuVendor : uint32_t {
    NONE  = 0,
    INTEL = 0x8086,
    AMD   = 0x1002, // Reserved for future AMD Radeon iGPU backend
    OTHER = 1
};

enum class X86IgpuArchProfile : int {
    DISABLED          = 0,
    INTEL_UHD_XELP    = 1,  // Active: Intel UHD Integrated Graphics (unified memory)
    INTEL_IRIS_XE_ARC = 2,  // Reserved: Higher-EU Intel Iris Xe / Arc Xe-HPG / Xe2
    AMD_RADEON_IGPU   = 3,  // Reserved: AMD Radeon Vega / RDNA2 / RDNA3+ integrated GPUs
    GENERIC_CL_TEST   = 99  // Opt-in unit-test harness (`MOECHER_IGPU_ALLOW_GENERIC_CL=1`)
};

enum class X86IgpuMode : int {
    OFF   = 0, // Pure CPU only
    AUTO  = 1, // Enable if supported Intel UHD iGPU is detected (default when --igpu is set)
    FORCE = 2  // Allow non-UHD / generic OpenCL GPU (for testing & future GPU bring-up)
};

struct X86IgpuInfo {
    bool               available           = false;
    bool               active              = false;
    X86IgpuVendor      vendor              = X86IgpuVendor::NONE;
    X86IgpuArchProfile profile             = X86IgpuArchProfile::DISABLED;
    std::string        device_name;
    std::string        vendor_name;
    std::string        driver_version;
    std::string        opencl_version;
    std::string        status_message;
    uint32_t           vendor_id           = 0;
    uint32_t           compute_units       = 0; // e.g. 32 EUs on i9-13950HX Intel UHD
    uint32_t           max_clock_mhz       = 0;
    uint64_t           global_mem_bytes    = 0;
    uint64_t           max_alloc_bytes     = 0;
    bool               unified_memory      = false;
    bool               has_intel_subgroups = false;
    bool               has_fp16            = false;
    bool               has_dp4a            = false;
    float              split_ratio         = 0.0f; // Fraction of output rows offloaded to iGPU (0..1)
    double             calibrated_igpu_gops = 0.0;
    double             calibrated_cpu_gops  = 0.0;
    uint64_t           dispatched_calls    = 0;
    uint64_t           dispatched_rows     = 0;
};

class X86IntegratedGpu {
public:
    static X86IntegratedGpu& instance();

    // Configure requested mode & optional fixed split ratio (< 0.0f means auto-calibrate).
    // Safe to call before or after first engine load; reads MOECHER_IGPU / MOECHER_IGPU_RATIO by default.
    void configure(X86IgpuMode mode, float fixed_ratio = -1.0f);

    // Initialize OpenCL runtime, select Intel UHD device, compile kernels, and calibrate split ratio.
    // Returns true if an integrated GPU accelerator is active and ready for co-execution.
    bool init();

    // Cleanly release OpenCL buffers, kernels, queue, and context.
    void shutdown();

    bool is_active() const noexcept {
        return active_.load(std::memory_order_relaxed);
    }

    float split_ratio() const noexcept {
        return split_ratio_.load(std::memory_order_relaxed);
    }

    void set_split_ratio(float ratio);

    // Returns true if `ggml_type` has a compiled native iGPU kernel for dimension `K`.
    bool supports_ggml_type(int32_t ggml_type, int K) const noexcept;

    // Decide how many rows `[0 .. n_igpu)` of an `[M, N] = [M, K] * [N, K]^T` projection
    // should run asynchronously on the iGPU while CPU AVX-VNNI/AVX2 threads compute `[n_igpu .. N)`.
    // Returns 0 when pure-CPU is faster (e.g. tiny matrices below launch amortization threshold).
    int plan_split_rows(int32_t ggml_type, int M, int N, int K) const noexcept;

    // Acquire exclusive iGPU queue lock without blocking worker threads (`try_to_lock`).
    // If acquired and dispatch succeeds, launches rows `[row_start .. row_start + n_rows)` asynchronously
    // on the iGPU and flushes the hardware command queue immediately so CPU threads can run in parallel.
    // `X_f32` is used for dense types (0=F32, 1=F16, 30=BF16); `X_q8_1` (`36` B/block) for quantized types.
    bool submit_project_rows_async(
        std::unique_lock<std::mutex>& out_lock,
        int32_t ggml_type,
        const void* W_base,
        int row_start,
        int n_rows,
        size_t row_bytes,
        const float* X_f32,
        const void* X_q8_1,
        int M,
        int K);

    // Wait for the in-flight iGPU projection launched by `submit_project_rows_async` and scatter/accumulate
    // the `[M, n_rows]` results into `Y[m * ld_y + row_start + r]`.
    void wait_and_commit_rows(
        std::unique_lock<std::mutex>& held_lock,
        float* Y,
        int row_start,
        int n_rows,
        int ld_y,
        int M,
        bool accum,
        float alpha);

    // Notify zero-copy cache when a `cpu_free()` block is released so recycled virtual addresses never collide.
    void notify_host_free(const void* ptr, size_t bytes);

    X86IgpuInfo get_info() const;
    std::string short_badge() const;

private:
    X86IntegratedGpu();
    ~X86IntegratedGpu();
    X86IntegratedGpu(const X86IntegratedGpu&) = delete;
    X86IntegratedGpu& operator=(const X86IntegratedGpu&) = delete;

    void apply_env_defaults_locked();
    void calibrate_split_ratio_locked();

    mutable std::mutex cfg_mtx_;
    std::mutex         dispatch_mtx_;
    std::atomic<bool>  initialized_{false};
    std::atomic<bool>  active_{false};
    std::atomic<float> split_ratio_{0.0f};
    std::atomic<uint64_t> dispatched_calls_{0};
    std::atomic<uint64_t> dispatched_rows_{0};

    X86IgpuMode        requested_mode_  = X86IgpuMode::OFF;
    float              requested_ratio_ = -1.0f; // < 0 => auto-calibrate
    bool               env_parsed_      = false;
    X86IgpuInfo        info_{};

    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace x86_igpu
} // namespace moecher
