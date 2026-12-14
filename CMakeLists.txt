cmake_minimum_required(VERSION 3.18)

option(USE_CPU "Build standalone pure-CPU x86_64 AVX2/AVX-512 (or SIMDe) backend without GPU dependencies" OFF)

if(NOT APPLE)
    option(USE_AMD "Build with standalone static-linked AMD RDNA/CDNA HIP backend modules" OFF)
    option(PORTABLE_RELEASE "Use portable x86_64 AVX2/FMA/F16C ISA instead of -march=native for redistributable binaries" OFF)
else()
    set(USE_AMD OFF)
    option(PORTABLE_RELEASE "Use portable x86_64 AVX2/FMA/F16C ISA instead of -march=native for redistributable binaries" OFF)
endif()

if(USE_CPU)
    set(USE_AMD OFF)
endif()

if(PORTABLE_RELEASE)
    set(MOECHER_LINUX_CPU_FLAGS "-mavx2 -mfma -mf16c")
else()
    set(MOECHER_LINUX_CPU_FLAGS "-march=native")
endif()

if(USE_CPU)
    project(moecher LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)

    set(_MOECHER_TARGET_X86 OFF)
    if(CMAKE_OSX_ARCHITECTURES MATCHES "x86_64")
        set(_MOECHER_TARGET_X86 ON)
    elseif(NOT CMAKE_OSX_ARCHITECTURES AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i686")
        set(_MOECHER_TARGET_X86 ON)
    endif()

    if(MSVC)
        add_compile_definitions(
            NOMINMAX
            WIN32_LEAN_AND_MEAN
            _CRT_SECURE_NO_WARNINGS
            CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=67108864
            CPPHTTPLIB_PAYLOAD_MAX_LENGTH=67108864
            CPPHTTPLIB_HEADER_MAX_LENGTH=1048576
            CPPHTTPLIB_REQUEST_URI_MAX_LENGTH=1048576
            USE_CPU
        )
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /O2 /arch:AVX2 /utf-8 /EHsc /bigobj")
    else()
        add_compile_definitions(
            CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=67108864
            CPPHTTPLIB_PAYLOAD_MAX_LENGTH=67108864
            CPPHTTPLIB_HEADER_MAX_LENGTH=1048576
            CPPHTTPLIB_REQUEST_URI_MAX_LENGTH=1048576
            USE_CPU
        )
        if(_MOECHER_TARGET_X86)
            if(APPLE OR PORTABLE_RELEASE)
                set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -mavx2 -mfma -mf16c -funroll-loops")
            else()
                set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 ${MOECHER_LINUX_CPU_FLAGS} -funroll-loops")
            endif()
        else()
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -funroll-loops")
        endif()
    endif()
elseif(APPLE)
    project(moecher LANGUAGES CXX OBJCXX)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_OBJCXX_STANDARD 17)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

    add_compile_definitions(
        CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=67108864
        CPPHTTPLIB_PAYLOAD_MAX_LENGTH=67108864
        CPPHTTPLIB_HEADER_MAX_LENGTH=1048576
        CPPHTTPLIB_REQUEST_URI_MAX_LENGTH=1048576
        USE_METAL
    )
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -funroll-loops")
    set(CMAKE_OBJCXX_FLAGS "${CMAKE_OBJCXX_FLAGS} -O3 -fobjc-arc -Wno-deprecated-declarations")
elseif(USE_AMD)
    project(moecher LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)

    if(MSVC)
        add_compile_definitions(
            NOMINMAX
            WIN32_LEAN_AND_MEAN
            _CRT_SECURE_NO_WARNINGS
            CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=67108864
            CPPHTTPLIB_PAYLOAD_MAX_LENGTH=67108864
            CPPHTTPLIB_HEADER_MAX_LENGTH=1048576
            CPPHTTPLIB_REQUEST_URI_MAX_LENGTH=1048576
            USE_AMD
        )
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /O2 /arch:AVX2 /utf-8 /EHsc /bigobj")
    else()
        add_compile_definitions(
            CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=67108864
            CPPHTTPLIB_PAYLOAD_MAX_LENGTH=67108864
            CPPHTTPLIB_HEADER_MAX_LENGTH=1048576
            CPPHTTPLIB_REQUEST_URI_MAX_LENGTH=1048576
            USE_AMD
        )
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 ${MOECHER_LINUX_CPU_FLAGS} -funroll-loops")
    endif()
else()
    # Prefer CUDA 12.9 toolchain if present to support sm_120a (Blackwell native Tensor Cores)
    if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS "/usr/local/cuda-12.9/bin/nvcc")
        set(CMAKE_CUDA_COMPILER "/usr/local/cuda-12.9/bin/nvcc")
    endif()

    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90;120a")
    endif()

    if(NOT DEFINED CMAKE_CUDA_FLAGS)
        set(CMAKE_CUDA_FLAGS "--allow-unsupported-compiler")
    endif()

    project(moecher LANGUAGES CXX CUDA)

    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_STANDARD 17)
    if(MSVC)
        add_compile_definitions(
            NOMINMAX
            WIN32_LEAN_AND_MEAN
            _CRT_SECURE_NO_WARNINGS
            CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=67108864
            CPPHTTPLIB_PAYLOAD_MAX_LENGTH=67108864
            CPPHTTPLIB_HEADER_MAX_LENGTH=1048576
            CPPHTTPLIB_REQUEST_URI_MAX_LENGTH=1048576
        )
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /O2 /arch:AVX2 /utf-8 /EHsc /bigobj")
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -Xcompiler=/utf-8,/EHsc,/O2,/bigobj --allow-unsupported-compiler")
    else()
        add_compile_definitions(
            CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=67108864
            CPPHTTPLIB_PAYLOAD_MAX_LENGTH=67108864
            CPPHTTPLIB_HEADER_MAX_LENGTH=1048576
            CPPHTTPLIB_REQUEST_URI_MAX_LENGTH=1048576
        )
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 ${MOECHER_LINUX_CPU_FLAGS} -funroll-loops")
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")
    endif()
endif()

option(ENABLE_UNSAFE_HOST_EXEC "Enable server-side OS command execution and shell invocation" OFF)
if(ENABLE_UNSAFE_HOST_EXEC)
    add_compile_definitions(ENABLE_UNSAFE_HOST_EXEC)
    message(STATUS "[SECURITY WARNING] ENABLE_UNSAFE_HOST_EXEC is ON. Server-side host shell execution compiled in.")
else()
    message(STATUS "[SECURITY] ENABLE_UNSAFE_HOST_EXEC is OFF. Binary cannot execute host OS shell commands.")
endif()

# ── Fetch header-only dependencies ──────────────────────────────────────────────
include(FetchContent)

FetchContent_Declare(
    httplib
    GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
    GIT_TAG        v0.18.3
)
set(HTTPLIB_REQUIRE_OPENSSL OFF CACHE BOOL "" FORCE)
set(HTTPLIB_REQUIRE_ZLIB OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG        v3.11.3
)

FetchContent_MakeAvailable(httplib nlohmann_json)

# ── Find CUDA libraries (NVIDIA CUDA builds only) ───────────────────────────────
if(NOT APPLE AND NOT USE_AMD AND NOT USE_CPU)
    find_package(CUDAToolkit REQUIRED)
endif()

# ── Standalone Static-Linked AMD Backend Modules (USE_AMD) ──────────────────────
if(USE_AMD)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(AMD_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/amd_gen")
    set(AMD_GEN_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/src/amd/scripts/gen_amd_module_cpp.py")

    add_custom_command(
        OUTPUT "${AMD_GEN_DIR}/amd_vision_gen.cpp"
        COMMAND "${Python3_EXECUTABLE}" "${AMD_GEN_SCRIPT}"
                --suite vision
                --src-root "${CMAKE_CURRENT_SOURCE_DIR}"
                --out-cpp "${AMD_GEN_DIR}/amd_vision_gen.cpp"
        DEPENDS "${AMD_GEN_SCRIPT}"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/vision_kernels.cu"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/vision_kernels.cuh"
        COMMENT "Generating AMD host/device module wrapper for vision kernels"
    )

    add_custom_command(
        OUTPUT "${AMD_GEN_DIR}/amd_activations_gen.cpp"
        COMMAND "${Python3_EXECUTABLE}" "${AMD_GEN_SCRIPT}"
                --suite activations
                --src-root "${CMAKE_CURRENT_SOURCE_DIR}"
                --out-cpp "${AMD_GEN_DIR}/amd_activations_gen.cpp"
        DEPENDS "${AMD_GEN_SCRIPT}"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/activations.cu"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/activations_tail.inl"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/activations.cuh"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/ggml-common.h"
        COMMENT "Generating AMD host/device module wrapper for activations & MoE kernels"
    )

    add_custom_command(
        OUTPUT "${AMD_GEN_DIR}/amd_qwen4_gen.cpp"
        COMMAND "${Python3_EXECUTABLE}" "${AMD_GEN_SCRIPT}"
                --suite qwen4
                --src-root "${CMAKE_CURRENT_SOURCE_DIR}"
                --out-cpp "${AMD_GEN_DIR}/amd_qwen4_gen.cpp"
        DEPENDS "${AMD_GEN_SCRIPT}"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/qwen4_kernels.cu"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/qwen4_kernels.cuh"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/ggml-common.h"
        COMMENT "Generating AMD host/device module wrapper for Qwen4 GGUF kernels"
    )

    add_custom_command(
        OUTPUT "${AMD_GEN_DIR}/amd_qwen4_family_gen.cpp"
        COMMAND "${Python3_EXECUTABLE}" "${AMD_GEN_SCRIPT}"
                --suite qwen4_family
                --src-root "${CMAKE_CURRENT_SOURCE_DIR}"
                --out-cpp "${AMD_GEN_DIR}/amd_qwen4_family_gen.cpp"
        DEPENDS "${AMD_GEN_SCRIPT}"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/qwen4_family_kernels.cu"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/qwen4_family_kernels.cuh"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/ggml-common.h"
        COMMENT "Generating AMD host/device module wrapper for Qwen4 Family GGUF kernels"
    )

    set(AMD_COMMON_INCLUDES
        "${CMAKE_CURRENT_SOURCE_DIR}/src/amd/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )

    add_library(moecher_amd_runtime STATIC
        src/amd/amd_runtime.cpp
    )
    target_include_directories(moecher_amd_runtime PUBLIC ${AMD_COMMON_INCLUDES})

    add_library(moecher_amd_blas STATIC
        src/amd/amd_blas.cpp
    )
    target_include_directories(moecher_amd_blas PUBLIC ${AMD_COMMON_INCLUDES})
    target_link_libraries(moecher_amd_blas PUBLIC moecher_amd_runtime)

    add_library(moecher_amd_vision STATIC
        "${AMD_GEN_DIR}/amd_vision_gen.cpp"
    )
    target_include_directories(moecher_amd_vision PUBLIC ${AMD_COMMON_INCLUDES})
    target_link_libraries(moecher_amd_vision PUBLIC moecher_amd_runtime)

    add_library(moecher_amd_activations STATIC
        "${AMD_GEN_DIR}/amd_activations_gen.cpp"
    )
    target_include_directories(moecher_amd_activations PUBLIC ${AMD_COMMON_INCLUDES})
    target_link_libraries(moecher_amd_activations PUBLIC moecher_amd_blas moecher_amd_runtime)

    add_library(moecher_amd_qwen4 STATIC
        "${AMD_GEN_DIR}/amd_qwen4_gen.cpp"
    )
    target_include_directories(moecher_amd_qwen4 PUBLIC ${AMD_COMMON_INCLUDES})
    target_link_libraries(moecher_amd_qwen4 PUBLIC moecher_amd_blas moecher_amd_runtime)

    add_library(moecher_amd_qwen4_family STATIC
        "${AMD_GEN_DIR}/amd_qwen4_family_gen.cpp"
    )
    target_include_directories(moecher_amd_qwen4_family PUBLIC ${AMD_COMMON_INCLUDES})
    target_link_libraries(moecher_amd_qwen4_family PUBLIC moecher_amd_blas moecher_amd_runtime)
endif()

# ── Main executable ────────────────────────────────────────────────────────────
if(USE_CPU)
    set(MOECHER_SOURCES
        src/main.cpp
        src/server.cpp
        src/logging.cpp
        src/agentic.cpp
        src/agent_platform.cpp
        src/agent_browser_memory.cpp
        src/audit_v2.cpp
        src/web_ui.cpp
        src/tokenizer.cpp
        src/multimodal.cpp
        src/zdb.cpp
        src/cpu/cpu_backend.cpp
        src/cpu/igpu/x86_igpu_intel.cpp
    )
    if(WIN32)
        list(APPEND MOECHER_SOURCES src/moecher.rc)
    endif()
elseif(APPLE)
    set(MOECHER_SOURCES
        src/main.cpp
        src/server.cpp
        src/logging.cpp
        src/agentic.cpp
        src/agent_platform.cpp
        src/agent_browser_memory.cpp
        src/audit_v2.cpp
        src/web_ui.cpp
        src/tokenizer.cpp
        src/multimodal.cpp
        src/zdb.cpp
        src/metal/metal_backend.mm
    )
elseif(USE_AMD)
    set(MOECHER_SOURCES
        src/main.cpp
        src/server.cpp
        src/logging.cpp
        src/agentic.cpp
        src/agent_platform.cpp
        src/agent_browser_memory.cpp
        src/audit_v2.cpp
        src/web_ui.cpp
        src/tokenizer.cpp
        src/multimodal.cpp
        src/zdb.cpp
    )
    if(WIN32)
        list(APPEND MOECHER_SOURCES src/moecher.rc)
    endif()
else()
    set(MOECHER_SOURCES
        src/main.cpp
        src/server.cpp
        src/logging.cpp
        src/agentic.cpp
        src/agent_platform.cpp
        src/agent_browser_memory.cpp
        src/audit_v2.cpp
        src/web_ui.cpp
        src/tokenizer.cpp
        src/multimodal.cpp
        src/zdb.cpp
        src/cuda/activations.cu
        src/cuda/vision_kernels.cu
        src/cuda/qwen4_kernels.cu
        src/cuda/qwen4_family_kernels.cu
    )
    if(WIN32)
        list(APPEND MOECHER_SOURCES src/moecher.rc)
    endif()
endif()

add_executable(moecher ${MOECHER_SOURCES})

if(NOT APPLE AND NOT USE_AMD AND NOT USE_CPU)
    set_target_properties(moecher PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        POSITION_INDEPENDENT_CODE ON
    )
endif()

if(USE_CPU)
    target_link_libraries(moecher PRIVATE
        httplib::httplib
        nlohmann_json::nlohmann_json
    )
    if(WIN32)
        target_link_libraries(moecher PRIVATE
            ws2_32
            crypt32
            winmm
            winhttp
            wininet
        )
    elseif(APPLE)
        target_link_libraries(moecher PRIVATE
            pthread
        )
    else()
        target_link_libraries(moecher PRIVATE
            pthread
            dl
        )
    endif()
elseif(APPLE)
    target_link_libraries(moecher PRIVATE
        "-framework Metal"
        "-framework MetalPerformanceShaders"
        "-framework Foundation"
        "-framework Accelerate"
        httplib::httplib
        nlohmann_json::nlohmann_json
        pthread
    )
elseif(USE_AMD)
    target_link_libraries(moecher PRIVATE
        moecher_amd_activations
        moecher_amd_qwen4
        moecher_amd_qwen4_family
        moecher_amd_vision
        moecher_amd_blas
        moecher_amd_runtime
        httplib::httplib
        nlohmann_json::nlohmann_json
    )
    if(WIN32)
        target_link_libraries(moecher PRIVATE
            ws2_32
            crypt32
            winmm
            winhttp
            wininet
        )
    else()
        target_link_libraries(moecher PRIVATE
            pthread
            dl
        )
    endif()
elseif(WIN32)
    target_link_libraries(moecher PRIVATE
        CUDA::cublas
        CUDA::cublasLt
        CUDA::cudart_static
        httplib::httplib
        nlohmann_json::nlohmann_json
        ws2_32
        crypt32
        winmm
        winhttp
        wininet
    )
else()
    set_target_properties(moecher PROPERTIES
        BUILD_RPATH "$ORIGIN;$ORIGIN/lib"
        INSTALL_RPATH "$ORIGIN;$ORIGIN/lib"
    )
    target_link_libraries(moecher PRIVATE
        CUDA::cublas
        CUDA::cublasLt
        CUDA::cudart_static
        httplib::httplib
        nlohmann_json::nlohmann_json
        pthread
        dl
    )
endif()

if(USE_AMD)
    target_include_directories(moecher PRIVATE
        src/amd/include
        src/cuda
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
elseif(USE_CPU)
    target_include_directories(moecher PRIVATE
        src/cuda
        src/cpu
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
else()
    target_include_directories(moecher PRIVATE
        src/cuda
        src/metal
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
endif()

if(USE_CPU)
    add_executable(test_cpu
        tests/test_cpu.cpp
        src/cpu/cpu_backend.cpp
        src/cpu/igpu/x86_igpu_intel.cpp
        src/logging.cpp
    )
    target_link_libraries(test_cpu PRIVATE
        nlohmann_json::nlohmann_json
    )
    if(NOT WIN32)
        target_link_libraries(test_cpu PRIVATE pthread)
        if(NOT APPLE)
            target_link_libraries(test_cpu PRIVATE dl)
        endif()
    endif()
    target_include_directories(test_cpu PRIVATE
        src/cuda
        src/cpu
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
elseif(APPLE)
    add_executable(test_metal
        tests/test_metal.cpp
        src/metal/metal_backend.mm
    )
    target_link_libraries(test_metal PRIVATE
        "-framework Metal"
        "-framework MetalPerformanceShaders"
        "-framework Foundation"
        "-framework Accelerate"
        nlohmann_json::nlohmann_json
        pthread
    )
    target_include_directories(test_metal PRIVATE
        src/cuda
        src/metal
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
endif()

if(NOT APPLE AND NOT USE_AMD AND NOT USE_CPU)
    add_executable(test_nemotron_ssm
        tests/test_nemotron_ssm.cu
    )
    target_link_libraries(test_nemotron_ssm PRIVATE
        CUDA::cudart_static
        nlohmann_json::nlohmann_json
    )
    target_include_directories(test_nemotron_ssm PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nemotron_bolt.cu")
        add_executable(test_nemotron_bolt
            tests/test_nemotron_bolt.cu
        )
        target_link_libraries(test_nemotron_bolt PRIVATE
            CUDA::cudart_static
            nlohmann_json::nlohmann_json
        )
        target_include_directories(test_nemotron_bolt PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
    endif()
endif()

# ── Minnie: Native Windows Desktop UI, System Tray & Workbench (Minnie.exe) ──
if(WIN32 AND MSVC)
    FetchContent_Declare(
        webview2
        URL https://www.nuget.org/api/v2/package/Microsoft.Web.WebView2/1.0.2903.40
        DOWNLOAD_NAME webview2-1.0.2903.40.zip
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(webview2)

    add_executable(Minnie WIN32
        installer/windows/MoecherWinApp.cpp
        src/minnie.rc
    )
    target_include_directories(Minnie PRIVATE
        "${webview2_SOURCE_DIR}/build/native/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/installer/shared"
    )
    target_link_libraries(Minnie PRIVATE
        "${webview2_SOURCE_DIR}/build/native/x64/WebView2LoaderStatic.lib"
        nlohmann_json::nlohmann_json
        dwmapi
        dxgi
        winhttp
        ws2_32
        shell32
        ole32
        oleaut32
        uuid
        shlwapi
        advapi32
        user32
        gdi32
        gdiplus
        version
    )
endif()

