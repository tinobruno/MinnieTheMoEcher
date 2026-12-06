#pragma once
// amd_runtime.hpp — Internal C++ interface for standalone AMD HIP + Comgr static modules

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace moecher_amd {

enum ModuleId : int {
    MOD_BLAS         = 0,
    MOD_VISION       = 1,
    MOD_ACTIVATIONS  = 2,
    MOD_QWEN4        = 3,
    MOD_QWEN4_FAMILY = 4,
    MOD_COUNT        = 5
};

struct VirtualFile {
    std::string name;
    std::string content;
};

struct LaunchConfig {
    dim3 grid;
    dim3 block;
    size_t shared_mem;
    cudaStream_t stream;
};

inline LaunchConfig make_launch_cfg(dim3 grid, dim3 block, size_t shared_mem = 0, cudaStream_t stream = nullptr) {
    return LaunchConfig{grid, block, shared_mem, stream};
}

// Initialize HIP + Comgr runtime (idempotent, thread-safe)
bool ensure_runtime_initialized();

// Return detected AMDGPU ISA string (e.g. "gfx1201", "gfx1100", "gfx942")
const std::string& get_gpu_arch_name();
bool is_rdna4_gfx12();
bool is_rdna3_gfx11();
size_t get_max_lds_bytes_per_block();

// Register a HIP kernel suite source + virtual headers for lazy/cached Comgr compilation
void register_module_source(
    ModuleId mod_id,
    const char* module_tag,
    const std::string& main_filename,
    const std::string& main_source,
    const std::vector<VirtualFile>& extra_includes);

// Resolve a HIP kernel function handle from its C++ __FUNCSIG__ / __PRETTY_FUNCTION__ signature
// or explicit C symbol name. Thread-safe; caches HSACO on disk.
void* resolve_kernel_by_funcsig(ModuleId mod_id, const char* func_sig);
void* resolve_kernel_by_c_name(ModuleId mod_id, const char* c_symbol_name);

// Raw HIP kernel launch via hipModuleLaunchKernel (automatically clamps dynamic LDS if needed)
void launch_raw_kernel(void* hip_func, const LaunchConfig& cfg, void** kernel_params);

// Thread-local launch configuration stack (mirrors __hipPushCallConfiguration / __cudaPushCallConfiguration,
// enabling native C++ default arguments, template argument deduction, and overload resolution!)
void tls_push_launch_cfg(const LaunchConfig& cfg);
LaunchConfig tls_pop_launch_cfg();

} // namespace moecher_amd
