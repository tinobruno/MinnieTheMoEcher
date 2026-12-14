#pragma once
// cpu_backend.h — Standalone x86_64 AVX2/AVX-512 (and SIMDe) Pure-CPU Runtime & BLAS Abstraction

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>

#if defined(USE_CPU)

// ── 16-bit Float Types for Pure-CPU Host ──────────────────────────────────────

struct alignas(2) __nv_bfloat16 {
    uint16_t __x;
    __nv_bfloat16() : __x(0) {}
    constexpr __nv_bfloat16(uint16_t raw, bool) : __x(raw) {}

    static inline __nv_bfloat16 from_float(float f) {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(u));
        // Round-to-nearest-even BF16 conversion (preserves NaNs)
        if ((u & 0x7FFFFFFFu) <= 0x7F800000u) {
            u += 0x7FFFu + ((u >> 16) & 1u);
        }
        return __nv_bfloat16((uint16_t)(u >> 16), true);
    }
    inline float to_float() const {
        uint32_t u = ((uint32_t)__x) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }
    explicit operator float() const { return to_float(); }
    bool operator==(const __nv_bfloat16& o) const { return __x == o.__x; }
    bool operator!=(const __nv_bfloat16& o) const { return __x != o.__x; }
};

struct alignas(4) __nv_bfloat162 {
    __nv_bfloat16 x;
    __nv_bfloat16 y;
};

struct alignas(2) half {
    uint16_t __x;
    half() : __x(0) {}
    constexpr half(uint16_t raw, bool) : __x(raw) {}

    static inline half from_float(float f) {
        uint32_t x;
        std::memcpy(&x, &f, sizeof(x));
        uint32_t sign = (x >> 16) & 0x8000u;
        int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = (x >> 13) & 0x3FFu;
        if (exp <= 0) return half((uint16_t)sign, true);
        if (exp >= 31) return half((uint16_t)(sign | 0x7C00u), true);
        return half((uint16_t)(sign | ((uint32_t)exp << 10) | mant), true);
    }
    inline float to_float() const {
        uint32_t sign = ((uint32_t)(__x & 0x8000u)) << 16;
        int32_t exp = ((__x >> 10) & 0x1Fu);
        uint32_t mant = (__x & 0x3FFu);
        if (exp == 0) {
            if (mant == 0) {
                float f;
                std::memcpy(&f, &sign, sizeof(f));
                return f;
            }
            float m = (float)mant * (1.0f / 1024.0f) * (1.0f / 16384.0f);
            return sign ? -m : m;
        }
        if (exp == 31) exp = 255;
        else exp = exp - 15 + 127;
        uint32_t res = sign | ((uint32_t)exp << 23) | (mant << 13);
        float f;
        std::memcpy(&f, &res, sizeof(f));
        return f;
    }
    explicit operator float() const { return to_float(); }
};

struct alignas(4) half2 {
    half x;
    half y;
};

static inline __nv_bfloat16 __float2bfloat16(float f) { return __nv_bfloat16::from_float(f); }
static inline float __bfloat162float(__nv_bfloat16 b) { return b.to_float(); }
static inline half __float2half(float f) { return half::from_float(f); }
static inline float __half2float(half h) { return h.to_float(); }

// ── CUDA Runtime Compatibility Layer for Pure CPU ─────────────────────────────

typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef void* cudaGraph_t;
typedef void* cudaGraphExec_t;

#ifndef __align__
#define __align__(n) alignas(n)
#endif

#if defined(_MSC_VER) && !defined(__restrict__)
#define __restrict__ __restrict
#endif

enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorMemoryAllocation = 1,
    cudaErrorInitializationError = 2,
    cudaErrorLaunchFailure = 3,
    cudaErrorPriorLaunchFailure = 4,
    cudaErrorLaunchTimeout = 5,
    cudaErrorLaunchOutOfResources = 6,
    cudaErrorInvalidDeviceFunction = 7,
    cudaErrorInvalidConfiguration = 8,
    cudaErrorInvalidDevice = 9,
    cudaErrorInvalidValue = 10,
    cudaErrorInvalidPitchValue = 11,
    cudaErrorInvalidSymbol = 12,
    cudaErrorUnmapBufferObjectFailed = 13,
    cudaErrorArrayIsMapped = 14,
    cudaErrorAlreadyMapped = 15,
    cudaErrorNoDevice = 16,
    cudaErrorAlreadyAcquired = 17,
    cudaErrorNotPermitted = 18,
    cudaErrorNotSupported = 19,
    cudaErrorPeerAccessAlreadyEnabled = 704,
    cudaErrorUnknown = 999
};

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4
};

enum cudaStreamCaptureMode {
    cudaStreamCaptureModeGlobal = 0,
    cudaStreamCaptureModeThreadLocal = 1,
    cudaStreamCaptureModeRelaxed = 2
};

enum cudaAccessProperty {
    cudaAccessPropertyNormal = 0,
    cudaAccessPropertyStreaming = 1,
    cudaAccessPropertyPersisting = 2
};

enum cudaLimit {
    cudaLimitStackSize = 0,
    cudaLimitPrintfFifoSize = 1,
    cudaLimitMallocHeapSize = 2,
    cudaLimitDevRuntimeSyncDepth = 3,
    cudaLimitDevRuntimePendingLaunchCount = 4,
    cudaLimitMaxL2FetchGranularity = 5,
    cudaLimitPersistingL2CacheSize = 6
};

#define cudaEventDisableTiming 0x02
#define cudaHostRegisterDefault 0x00
#define cudaHostAllocDefault 0x00
#define cudaHostAllocPortable 0x01
#define cudaHostAllocMapped 0x02
#define cudaHostAllocWriteCombined 0x04
#define cudaStreamDefault 0x00
#define cudaStreamNonBlocking 0x01
#define cudaDeviceScheduleSpin 0x01

struct cudaAccessPolicyWindow {
    void* base_ptr;
    size_t num_bytes;
    float hitRatio;
    cudaAccessProperty hitProp;
    cudaAccessProperty missProp;
};

struct cudaStreamAttrValue {
    cudaAccessPolicyWindow accessPolicyWindow;
};

enum cudaStreamAttrID {
    cudaStreamAttributeAccessPolicyWindow = 1
};

struct cudaDeviceProp {
    char name[256];
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int regsPerBlock;
    int warpSize;
    size_t memPitch;
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
    size_t totalConstMem;
    int major;
    int minor;
    int clockRate;
    size_t textureAlignment;
    int multiProcessorCount;
    int integrated;
    int canMapHostMemory;
    size_t persistingL2CacheMaxSize;
};

#ifdef __cplusplus
extern "C" {
#endif

void cpu_init();
void* cpu_malloc(size_t bytes);
void cpu_free(void* ptr);
void cpu_memcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind);
void cpu_memset(void* ptr, int value, size_t bytes);
void cpu_get_device_properties(cudaDeviceProp* prop, int device);
void cpu_get_mem_info(size_t* free_bytes, size_t* total_bytes);
uint64_t cpu_now_ns();

#ifdef __cplusplus
}
#endif

template <typename T>
inline cudaError_t cudaMalloc(T** devPtr, size_t size) {
    *devPtr = (T*)cpu_malloc(size);
    return (*devPtr || size == 0) ? cudaSuccess : cudaErrorMemoryAllocation;
}

inline cudaError_t cudaFree(void* devPtr) {
    cpu_free(devPtr);
    return cudaSuccess;
}

template <typename T>
inline cudaError_t cudaMallocHost(T** ptr, size_t size) {
    *ptr = (T*)cpu_malloc(size);
    return (*ptr || size == 0) ? cudaSuccess : cudaErrorMemoryAllocation;
}

template <typename T>
inline cudaError_t cudaHostAlloc(T** pHost, size_t size, unsigned int flags = 0) {
    (void)flags;
    *pHost = (T*)cpu_malloc(size);
    return (*pHost || size == 0) ? cudaSuccess : cudaErrorMemoryAllocation;
}

template <typename T, typename U>
inline cudaError_t cudaHostGetDevicePointer(T** pDevice, U* pHost, unsigned int flags = 0) {
    (void)flags;
    *pDevice = reinterpret_cast<T*>(pHost);
    return cudaSuccess;
}

template <typename T>
inline cudaError_t cudaMallocManaged(T** devPtr, size_t size, unsigned int flags = 0) {
    (void)flags;
    *devPtr = (T*)cpu_malloc(size);
    return (*devPtr || size == 0) ? cudaSuccess : cudaErrorMemoryAllocation;
}

inline cudaError_t cudaFreeHost(void* ptr) {
    cpu_free(ptr);
    return cudaSuccess;
}

inline cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned int flags) {
    (void)ptr; (void)size; (void)flags;
    return cudaSuccess;
}

inline cudaError_t cudaHostUnregister(void* ptr) {
    (void)ptr;
    return cudaSuccess;
}

inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
    cpu_memcpy(dst, src, count, kind);
    return cudaSuccess;
}

inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream = 0) {
    (void)stream;
    cpu_memcpy(dst, src, count, kind);
    return cudaSuccess;
}

inline cudaError_t cudaMemset(void* devPtr, int value, size_t count) {
    cpu_memset(devPtr, value, count);
    return cudaSuccess;
}

inline cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream = 0) {
    (void)stream;
    cpu_memset(devPtr, value, count);
    return cudaSuccess;
}

inline cudaError_t cudaStreamCreate(cudaStream_t* pStream) {
    if (pStream) *pStream = (cudaStream_t)0x1;
    return cudaSuccess;
}

inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags) {
    (void)flags;
    if (pStream) *pStream = (cudaStream_t)0x1;
    return cudaSuccess;
}

inline cudaError_t cudaStreamQuery(cudaStream_t stream) { (void)stream; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t stream) { (void)stream; return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t stream) { (void)stream; return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }

inline cudaError_t cudaEventCreate(cudaEvent_t* event) {
    uint64_t* ts = new uint64_t(0);
    if (event) *event = (cudaEvent_t)ts;
    else delete ts;
    return cudaSuccess;
}

inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
    (void)flags;
    return cudaEventCreate(event);
}

inline cudaError_t cudaEventDestroy(cudaEvent_t event) {
    if (event && (uintptr_t)event > 0x10) delete (uint64_t*)event;
    return cudaSuccess;
}

inline cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream = 0) {
    (void)stream;
    if (event && (uintptr_t)event > 0x10) *((uint64_t*)event) = cpu_now_ns();
    return cudaSuccess;
}

inline cudaError_t cudaEventSynchronize(cudaEvent_t event) { (void)event; return cudaSuccess; }

inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
    if (ms) {
        if (start && end && (uintptr_t)start > 0x10 && (uintptr_t)end > 0x10) {
            uint64_t t0 = *((uint64_t*)start);
            uint64_t t1 = *((uint64_t*)end);
            *ms = (t1 >= t0) ? (float)((double)(t1 - t0) * 1e-6) : 0.0f;
        } else {
            *ms = 0.0f;
        }
    }
    return cudaSuccess;
}

inline cudaError_t cudaGetDeviceCount(int* count) { if (count) *count = 1; return cudaSuccess; }
inline cudaError_t cudaDeviceCanAccessPeer(int* canAccessPeer, int device, int peerDevice) {
    (void)device; (void)peerDevice;
    if (canAccessPeer) *canAccessPeer = 0;
    return cudaSuccess;
}
inline cudaError_t cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags) {
    (void)peerDevice; (void)flags;
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyPeerAsync(void* dst, int dstDevice, const void* src, int srcDevice, size_t count, cudaStream_t stream = 0) {
    (void)dstDevice; (void)srcDevice; (void)stream;
    cpu_memcpy(dst, src, count, cudaMemcpyDeviceToDevice);
    return cudaSuccess;
}
inline cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags = 0) {
    (void)stream; (void)event; (void)flags;
    return cudaSuccess;
}

inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device) {
    cpu_get_device_properties(prop, device);
    return cudaSuccess;
}

inline cudaError_t cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
    cpu_get_mem_info(free_bytes, total_bytes);
    return cudaSuccess;
}

inline cudaError_t cudaSetDevice(int device) { (void)device; return cudaSuccess; }
inline cudaError_t cudaSetDeviceFlags(unsigned int flags) { (void)flags; return cudaSuccess; }
inline cudaError_t cudaDeviceSetLimit(cudaLimit limit, size_t value) { (void)limit; (void)value; return cudaSuccess; }
inline cudaError_t cudaStreamSetAttribute(cudaStream_t stream, cudaStreamAttrID attr, const cudaStreamAttrValue* value) {
    (void)stream; (void)attr; (void)value;
    return cudaSuccess;
}
inline const char* cudaGetErrorString(cudaError_t error) {
    switch (error) {
        case cudaSuccess: return "cudaSuccess";
        case cudaErrorMemoryAllocation: return "cudaErrorMemoryAllocation";
        case cudaErrorNotSupported: return "cudaErrorNotSupported";
        default: return "cudaErrorUnknown";
    }
}
inline cudaError_t cudaGetLastError() { return cudaSuccess; }

inline cudaError_t cudaStreamBeginCapture(cudaStream_t s, cudaStreamCaptureMode m) { (void)s; (void)m; return cudaErrorNotSupported; }
inline cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* g) { (void)s; (void)g; return cudaErrorNotSupported; }
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* ge, cudaGraph_t g, void* a, void* b, size_t c) {
    (void)ge; (void)g; (void)a; (void)b; (void)c;
    return cudaErrorNotSupported;
}
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t ge, cudaStream_t s) { (void)ge; (void)s; return cudaErrorNotSupported; }
inline cudaError_t cudaGraphDestroy(cudaGraph_t g) { (void)g; return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t ge) { (void)ge; return cudaSuccess; }

// ── cuBLAS & cuBLASLt Compatibility Layer for Pure CPU ────────────────────────

typedef void* cublasHandle_t;
enum cublasStatus_t {
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_STATUS_NOT_INITIALIZED = 1,
    CUBLAS_STATUS_ALLOC_FAILED = 2,
    CUBLAS_STATUS_INVALID_VALUE = 3,
    CUBLAS_STATUS_ARCH_MISMATCH = 4,
    CUBLAS_STATUS_MAPPING_ERROR = 5,
    CUBLAS_STATUS_EXECUTION_FAILED = 6,
    CUBLAS_STATUS_INTERNAL_ERROR = 7,
    CUBLAS_STATUS_NOT_SUPPORTED = 8,
    CUBLAS_STATUS_LICENSE_ERROR = 9
};

enum cublasOperation_t {
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUBLAS_OP_C = 2
};

enum cudaDataType_t {
    CUDA_R_32F = 0,
    CUDA_R_16F = 2,
    CUDA_R_16BF = 14,
    CUDA_R_8F_E4M3 = 28
};

enum cublasComputeType_t {
    CUBLAS_COMPUTE_16F = 64,
    CUBLAS_COMPUTE_32F = 68
};

enum cublasGemmAlgo_t {
    CUBLAS_GEMM_DEFAULT = -1
};

enum cublasMath_t {
    CUBLAS_DEFAULT_MATH = 0
};

#ifdef __cplusplus
extern "C" {
#endif

cublasStatus_t cpu_cublas_create(cublasHandle_t* handle);
cublasStatus_t cpu_cublas_destroy(cublasHandle_t handle);
cublasStatus_t cpu_cublas_set_stream(cublasHandle_t handle, cudaStream_t stream);

cublasStatus_t cpu_gemm_ex(
    cublasHandle_t handle,
    cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const void* alpha,
    const void* A, cudaDataType_t Atype, int lda,
    const void* B, cudaDataType_t Btype, int ldb,
    const void* beta,
    void* C, cudaDataType_t Ctype, int ldc,
    cublasComputeType_t computeType,
    cublasGemmAlgo_t algo);

cublasStatus_t cpu_gemm_strided_batched_ex(
    cublasHandle_t handle,
    cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const void* alpha,
    const void* A, cudaDataType_t Atype, int lda, long long strideA,
    const void* B, cudaDataType_t Btype, int ldb, long long strideB,
    const void* beta,
    void* C, cudaDataType_t Ctype, int ldc, long long strideC,
    int batchCount,
    cublasComputeType_t computeType,
    cublasGemmAlgo_t algo);

#ifdef __cplusplus
}
#endif

inline cublasStatus_t cublasCreate(cublasHandle_t* handle) { return cpu_cublas_create(handle); }
inline cublasStatus_t cublasDestroy(cublasHandle_t handle) { return cpu_cublas_destroy(handle); }
inline cublasStatus_t cublasSetStream(cublasHandle_t handle, cudaStream_t stream) { return cpu_cublas_set_stream(handle, stream); }
inline cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode) { (void)handle; (void)mode; return CUBLAS_STATUS_SUCCESS; }

inline cublasStatus_t cublasGemmEx(
    cublasHandle_t handle,
    cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const void* alpha,
    const void* A, cudaDataType_t Atype, int lda,
    const void* B, cudaDataType_t Btype, int ldb,
    const void* beta,
    void* C, cudaDataType_t Ctype, int ldc,
    cublasComputeType_t computeType,
    cublasGemmAlgo_t algo)
{
    return cpu_gemm_ex(handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc, computeType, algo);
}

inline cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t handle,
    cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const void* alpha,
    const void* A, cudaDataType_t Atype, int lda, long long strideA,
    const void* B, cudaDataType_t Btype, int ldb, long long strideB,
    const void* beta,
    void* C, cudaDataType_t Ctype, int ldc, long long strideC,
    int batchCount,
    cublasComputeType_t computeType,
    cublasGemmAlgo_t algo)
{
    return cpu_gemm_strided_batched_ex(handle, transa, transb, m, n, k, alpha, A, Atype, lda, strideA, B, Btype, ldb, strideB, beta, C, Ctype, ldc, strideC, batchCount, computeType, algo);
}

typedef void* cublasLtHandle_t;
typedef void* cublasLtMatmulDesc_t;
typedef void* cublasLtMatrixLayout_t;
typedef void* cublasLtMatmulPreference_t;

struct cublasLtMatmulAlgo_t { uint8_t data[64]; };
struct cublasLtMatmulHeuristicResult_t {
    cublasLtMatmulAlgo_t algo;
    int state;
};

enum cublasLtMatmulDescAttributes_t {
    CUBLASLT_MATMUL_DESC_TRANSA = 0,
    CUBLASLT_MATMUL_DESC_TRANSB = 1
};

enum cublasLtMatmulPreferenceAttributes_t {
    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1
};

inline cublasStatus_t cublasLtCreate(cublasLtHandle_t* h) { if (h) *h = (void*)0x1; return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasLtDestroy(cublasLtHandle_t h) { (void)h; return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t* d, cublasComputeType_t ct, cudaDataType_t st) {
    (void)ct; (void)st;
    if (d) *d = (void*)0x2;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t d) { (void)d; return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t d, cublasLtMatmulDescAttributes_t a, const void* b, size_t s) {
    (void)d; (void)a; (void)b; (void)s;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t* l, cudaDataType_t t, uint64_t r, uint64_t c, int64_t ld) {
    (void)t; (void)r; (void)c; (void)ld;
    if (l) *l = (void*)0x3;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t l) { (void)l; return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t* p) { if (p) *p = (void*)0x4; return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t p) { (void)p; return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t p, cublasLtMatmulPreferenceAttributes_t a, const void* b, size_t s) {
    (void)p; (void)a; (void)b; (void)s;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasLtMatmulAlgoGetHeuristic(
    cublasLtHandle_t lh, cublasLtMatmulDesc_t od,
    cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd,
    cublasLtMatrixLayout_t Cd, cublasLtMatrixLayout_t Dd,
    cublasLtMatmulPreference_t pref, int req,
    cublasLtMatmulHeuristicResult_t* res, int* ret)
{
    (void)lh; (void)od; (void)Ad; (void)Bd; (void)Cd; (void)Dd; (void)pref; (void)req; (void)res;
    if (ret) *ret = 0;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasLtMatmul(
    cublasLtHandle_t lh, cublasLtMatmulDesc_t cd, const void* alpha,
    const void* A, cublasLtMatrixLayout_t Ad,
    const void* B, cublasLtMatrixLayout_t Bd, const void* beta,
    const void* C, cublasLtMatrixLayout_t Cd,
    void* D, cublasLtMatrixLayout_t Dd,
    const void* algo, void* ws, size_t wss, cudaStream_t stream)
{
    (void)lh; (void)cd; (void)alpha; (void)A; (void)Ad; (void)B; (void)Bd; (void)beta;
    (void)C; (void)Cd; (void)D; (void)Dd; (void)algo; (void)ws; (void)wss; (void)stream;
    return CUBLAS_STATUS_NOT_SUPPORTED;
}

#endif // USE_CPU

