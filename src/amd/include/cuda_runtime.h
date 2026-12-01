#ifndef MOECHER_AMD_CUDA_RUNTIME_H
#define MOECHER_AMD_CUDA_RUNTIME_H

// Clean CUDA Runtime compatibility header for AMD RDNA / CDNA GPUs (HIP + Comgr backend)
// Used by standalone static-linked AMD modules without modifying any existing engine/model files.

#include <cstddef>
#include <cstdint>

#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __constant__
#define __constant__
#endif
#ifndef __managed__
#define __managed__
#endif
#ifndef __forceinline__
#if defined(_MSC_VER)
#define __forceinline__ __forceinline
#else
#define __forceinline__ inline __attribute__((always_inline))
#endif
#endif
#ifndef __noinline__
#if defined(_MSC_VER)
#define __noinline__ __declspec(noinline)
#else
#define __noinline__ __attribute__((noinline))
#endif
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#ifndef __align__
#define __align__(n) alignas(n)
#endif
#ifndef __restrict__
#if defined(_MSC_VER)
#define __restrict__ __restrict
#endif
#endif

// ── Vector Types ───────────────────────────────────────────────────────────────

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
};

struct alignas(4) char4 { signed char x, y, z, w; };
struct alignas(4) uchar4 { unsigned char x, y, z, w; };
struct alignas(4) short2 { short x, y; };
struct alignas(4) ushort2 { unsigned short x, y; };
struct alignas(8) int2 { int x, y; };
struct int3 { int x, y, z; };
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(8) uint2 { unsigned int x, y; };
struct uint3 { unsigned int x, y, z; };
struct alignas(16) uint4 { unsigned int x, y, z, w; };
struct alignas(16) ulonglong2 { unsigned long long x, y; };
struct alignas(8) float2 { float x, y; };
struct float3 { float x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };

static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline float3 make_float3(float x, float y, float z) { return {x, y, z}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline int2 make_int2(int x, int y) { return {x, y}; }
static inline int3 make_int3(int x, int y, int z) { return {x, y, z}; }
static inline int4 make_int4(int x, int y, int z, int w) { return {x, y, z, w}; }
static inline uint2 make_uint2(unsigned int x, unsigned int y) { return {x, y}; }
static inline uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z) { return {x, y, z}; }
static inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { return {x, y, z, w}; }

// ── Opaque Handles & Enums ─────────────────────────────────────────────────────

typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef void* cudaGraph_t;
typedef void* cudaGraphExec_t;
typedef void* cudaGraphNode_t;

enum cudaError_t : int {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInitializationError = 3,
    cudaErrorCudartUnloading = 4,
    cudaErrorProfilerDisabled = 5,
    cudaErrorInvalidConfiguration = 9,
    cudaErrorInvalidPitchValue = 12,
    cudaErrorInvalidSymbol = 13,
    cudaErrorInvalidDevicePointer = 17,
    cudaErrorInvalidMemcpyDirection = 21,
    cudaErrorInsufficientDriver = 35,
    cudaErrorNoDevice = 100,
    cudaErrorInvalidDevice = 101,
    cudaErrorNotReady = 600,
    cudaErrorIllegalAddress = 700,
    cudaErrorLaunchOutOfResources = 701,
    cudaErrorPeerAccessAlreadyEnabled = 704,
    cudaErrorPeerAccessNotEnabled = 705,
    cudaErrorNotSupported = 801,
    cudaErrorStreamCaptureUnsupported = 900,
    cudaErrorUnknown = 999
};

enum cudaMemcpyKind : int {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4
};

enum cudaStreamCaptureMode : int {
    cudaStreamCaptureModeGlobal = 0,
    cudaStreamCaptureModeThreadLocal = 1,
    cudaStreamCaptureModeRelaxed = 2
};

enum cudaAccessProperty : int {
    cudaAccessPropertyNormal = 0,
    cudaAccessPropertyStreaming = 1,
    cudaAccessPropertyPersisting = 2
};

enum cudaLimit : int {
    cudaLimitStackSize = 0,
    cudaLimitPrintfFifoSize = 1,
    cudaLimitMallocHeapSize = 2,
    cudaLimitDevRuntimeSyncDepth = 3,
    cudaLimitDevRuntimePendingLaunchCount = 4,
    cudaLimitMaxL2FetchGranularity = 5,
    cudaLimitPersistingL2CacheSize = 6
};

enum cudaFuncAttribute : int {
    cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
    cudaFuncAttributePreferredSharedMemoryCarveout = 9
};

#define cudaStreamDefault           0x00u
#define cudaStreamNonBlocking       0x01u
#define cudaEventDefault            0x00u
#define cudaEventBlockingSync       0x01u
#define cudaEventDisableTiming      0x02u
#define cudaHostAllocDefault        0x00u
#define cudaHostAllocPortable       0x01u
#define cudaHostAllocMapped         0x02u
#define cudaHostAllocWriteCombined  0x04u
#define cudaHostRegisterDefault     0x00u
#define cudaHostRegisterPortable    0x01u
#define cudaHostRegisterMapped      0x02u
#define cudaDeviceScheduleAuto      0x00u
#define cudaDeviceScheduleSpin      0x01u
#define cudaDeviceScheduleYield     0x02u
#define cudaDeviceMapHost           0x08u
#define cudaMemAttachGlobal         0x01u

struct cudaAccessPolicyWindow {
    void* base_ptr;
    size_t num_bytes;
    float hitRatio;
    cudaAccessProperty hitProp;
    cudaAccessProperty missProp;
};

union cudaStreamAttrValue {
    cudaAccessPolicyWindow accessPolicyWindow;
    int syncPolicy;
};

enum cudaStreamAttrID : int {
    cudaStreamAttributeAccessPolicyWindow = 1,
    cudaStreamAttributeSynchronizationPolicy = 3
};

struct cudaFuncAttributes {
    size_t sharedSizeBytes;
    size_t constSizeBytes;
    size_t localSizeBytes;
    int maxThreadsPerBlock;
    int numRegs;
    int ptxVersion;
    int binaryVersion;
    int cacheModeCA;
    int maxDynamicSharedSizeBytes;
    int preferredShmemCarveout;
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
    int clockRate;
    size_t totalConstMem;
    int major;
    int minor;
    size_t textureAlignment;
    int deviceOverlap;
    int multiProcessorCount;
    int kernelExecTimeoutEnabled;
    int integrated;
    int canMapHostMemory;
    int computeMode;
    int concurrentKernels;
    int ECCEnabled;
    int pciBusID;
    int pciDeviceID;
    int pciDomainID;
    int tccDriver;
    int asyncEngineCount;
    int unifiedAddressing;
    int memoryClockRate;
    int memoryBusWidth;
    int l2CacheSize;
    size_t persistingL2CacheMaxSize;
    int maxThreadsPerMultiProcessor;
    size_t sharedMemPerMultiprocessor;
    size_t sharedMemPerBlockOptin;
    char gcnArchName[64];
};

// ── Runtime API Functions (Implemented in static module moecher_amd_runtime) ───

#ifdef __cplusplus
extern "C" {
#endif

cudaError_t moecher_amd_malloc(void** devPtr, size_t size);
cudaError_t moecher_amd_free(void* devPtr);
cudaError_t moecher_amd_malloc_host(void** ptr, size_t size, unsigned int flags);
cudaError_t moecher_amd_free_host(void* ptr);
cudaError_t moecher_amd_malloc_managed(void** devPtr, size_t size, unsigned int flags);
cudaError_t moecher_amd_host_register(void* ptr, size_t size, unsigned int flags);
cudaError_t moecher_amd_host_unregister(void* ptr);
cudaError_t moecher_amd_host_get_device_pointer(void** pDevice, void* pHost, unsigned int flags);

cudaError_t moecher_amd_memcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
cudaError_t moecher_amd_memcpy_async(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream);
cudaError_t moecher_amd_memcpy_peer_async(void* dst, int dstDevice, const void* src, int srcDevice, size_t count, cudaStream_t stream);
cudaError_t moecher_amd_memset(void* devPtr, int value, size_t count);
cudaError_t moecher_amd_memset_async(void* devPtr, int value, size_t count, cudaStream_t stream);

cudaError_t moecher_amd_get_device_count(int* count);
cudaError_t moecher_amd_get_device(int* device);
cudaError_t moecher_amd_set_device(int device);
cudaError_t moecher_amd_set_device_flags(unsigned int flags);
cudaError_t moecher_amd_get_device_properties(cudaDeviceProp* prop, int device);
cudaError_t moecher_amd_mem_get_info(size_t* free_bytes, size_t* total_bytes);
cudaError_t moecher_amd_device_synchronize(void);
cudaError_t moecher_amd_device_set_limit(cudaLimit limit, size_t value);
cudaError_t moecher_amd_device_can_access_peer(int* canAccessPeer, int device, int peerDevice);
cudaError_t moecher_amd_device_enable_peer_access(int peerDevice, unsigned int flags);

cudaError_t moecher_amd_stream_create(cudaStream_t* pStream);
cudaError_t moecher_amd_stream_create_with_flags(cudaStream_t* pStream, unsigned int flags);
cudaError_t moecher_amd_stream_destroy(cudaStream_t stream);
cudaError_t moecher_amd_stream_synchronize(cudaStream_t stream);
cudaError_t moecher_amd_stream_query(cudaStream_t stream);
cudaError_t moecher_amd_stream_wait_event(cudaStream_t stream, cudaEvent_t event, unsigned int flags);
cudaError_t moecher_amd_stream_set_attribute(cudaStream_t stream, cudaStreamAttrID attr, const cudaStreamAttrValue* value);

cudaError_t moecher_amd_event_create(cudaEvent_t* event);
cudaError_t moecher_amd_event_create_with_flags(cudaEvent_t* event, unsigned int flags);
cudaError_t moecher_amd_event_destroy(cudaEvent_t event);
cudaError_t moecher_amd_event_record(cudaEvent_t event, cudaStream_t stream);
cudaError_t moecher_amd_event_synchronize(cudaEvent_t event);
cudaError_t moecher_amd_event_query(cudaEvent_t event);
cudaError_t moecher_amd_event_elapsed_time(float* ms, cudaEvent_t start, cudaEvent_t end);

cudaError_t moecher_amd_stream_begin_capture(cudaStream_t stream, cudaStreamCaptureMode mode);
cudaError_t moecher_amd_stream_end_capture(cudaStream_t stream, cudaGraph_t* pGraph);
cudaError_t moecher_amd_graph_instantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph, cudaGraphNode_t* pErrorNode, char* pLogBuffer, size_t bufferSize);
cudaError_t moecher_amd_graph_launch(cudaGraphExec_t graphExec, cudaStream_t stream);
cudaError_t moecher_amd_graph_destroy(cudaGraph_t graph);
cudaError_t moecher_amd_graph_exec_destroy(cudaGraphExec_t graphExec);

cudaError_t moecher_amd_get_last_error(void);
cudaError_t moecher_amd_peek_at_last_error(void);
const char* moecher_amd_get_error_string(cudaError_t error);

#ifdef __cplusplus
}
#endif

// ── Inline CUDA Runtime Wrappers ───────────────────────────────────────────────

inline cudaError_t cudaMalloc(void** devPtr, size_t size) { return moecher_amd_malloc(devPtr, size); }
template <typename T>
inline cudaError_t cudaMalloc(T** devPtr, size_t size) { return moecher_amd_malloc(reinterpret_cast<void**>(devPtr), size); }

inline cudaError_t cudaFree(void* devPtr) { return moecher_amd_free(devPtr); }

inline cudaError_t cudaMallocHost(void** ptr, size_t size) { return moecher_amd_malloc_host(ptr, size, cudaHostAllocDefault); }
template <typename T>
inline cudaError_t cudaMallocHost(T** ptr, size_t size) { return moecher_amd_malloc_host(reinterpret_cast<void**>(ptr), size, cudaHostAllocDefault); }

inline cudaError_t cudaHostAlloc(void** ptr, size_t size, unsigned int flags = cudaHostAllocDefault) { return moecher_amd_malloc_host(ptr, size, flags); }
template <typename T>
inline cudaError_t cudaHostAlloc(T** ptr, size_t size, unsigned int flags = cudaHostAllocDefault) { return moecher_amd_malloc_host(reinterpret_cast<void**>(ptr), size, flags); }

inline cudaError_t cudaFreeHost(void* ptr) { return moecher_amd_free_host(ptr); }

inline cudaError_t cudaMallocManaged(void** devPtr, size_t size, unsigned int flags = cudaMemAttachGlobal) { return moecher_amd_malloc_managed(devPtr, size, flags); }
template <typename T>
inline cudaError_t cudaMallocManaged(T** devPtr, size_t size, unsigned int flags = cudaMemAttachGlobal) { return moecher_amd_malloc_managed(reinterpret_cast<void**>(devPtr), size, flags); }

inline cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned int flags = cudaHostRegisterDefault) { return moecher_amd_host_register(ptr, size, flags); }
inline cudaError_t cudaHostUnregister(void* ptr) { return moecher_amd_host_unregister(ptr); }
inline cudaError_t cudaHostGetDevicePointer(void** pDevice, void* pHost, unsigned int flags = 0) { return moecher_amd_host_get_device_pointer(pDevice, pHost, flags); }
template <typename T>
inline cudaError_t cudaHostGetDevicePointer(T** pDevice, void* pHost, unsigned int flags = 0) { return moecher_amd_host_get_device_pointer(reinterpret_cast<void**>(pDevice), pHost, flags); }

inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) { return moecher_amd_memcpy(dst, src, count, kind); }
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream = nullptr) { return moecher_amd_memcpy_async(dst, src, count, kind, stream); }
inline cudaError_t cudaMemcpyPeerAsync(void* dst, int dstDevice, const void* src, int srcDevice, size_t count, cudaStream_t stream = nullptr) { return moecher_amd_memcpy_peer_async(dst, dstDevice, src, srcDevice, count, stream); }
inline cudaError_t cudaMemset(void* devPtr, int value, size_t count) { return moecher_amd_memset(devPtr, value, count); }
inline cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream = nullptr) { return moecher_amd_memset_async(devPtr, value, count, stream); }

inline cudaError_t cudaGetDeviceCount(int* count) { return moecher_amd_get_device_count(count); }
inline cudaError_t cudaGetDevice(int* device) { return moecher_amd_get_device(device); }
inline cudaError_t cudaSetDevice(int device) { return moecher_amd_set_device(device); }
inline cudaError_t cudaSetDeviceFlags(unsigned int flags) { return moecher_amd_set_device_flags(flags); }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device) { return moecher_amd_get_device_properties(prop, device); }
inline cudaError_t cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes) { return moecher_amd_mem_get_info(free_bytes, total_bytes); }
inline cudaError_t cudaDeviceSynchronize() { return moecher_amd_device_synchronize(); }
inline cudaError_t cudaDeviceSetLimit(cudaLimit limit, size_t value) { return moecher_amd_device_set_limit(limit, value); }
inline cudaError_t cudaDeviceCanAccessPeer(int* canAccessPeer, int device, int peerDevice) { return moecher_amd_device_can_access_peer(canAccessPeer, device, peerDevice); }
inline cudaError_t cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags = 0) { return moecher_amd_device_enable_peer_access(peerDevice, flags); }

inline cudaError_t cudaStreamCreate(cudaStream_t* pStream) { return moecher_amd_stream_create(pStream); }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags) { return moecher_amd_stream_create_with_flags(pStream, flags); }
inline cudaError_t cudaStreamDestroy(cudaStream_t stream) { return moecher_amd_stream_destroy(stream); }
inline cudaError_t cudaStreamSynchronize(cudaStream_t stream) { return moecher_amd_stream_synchronize(stream); }
inline cudaError_t cudaStreamQuery(cudaStream_t stream) { return moecher_amd_stream_query(stream); }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags = 0) { return moecher_amd_stream_wait_event(stream, event, flags); }
inline cudaError_t cudaStreamSetAttribute(cudaStream_t stream, cudaStreamAttrID attr, const cudaStreamAttrValue* value) { return moecher_amd_stream_set_attribute(stream, attr, value); }

inline cudaError_t cudaEventCreate(cudaEvent_t* event) { return moecher_amd_event_create(event); }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) { return moecher_amd_event_create_with_flags(event, flags); }
inline cudaError_t cudaEventDestroy(cudaEvent_t event) { return moecher_amd_event_destroy(event); }
inline cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream = nullptr) { return moecher_amd_event_record(event, stream); }
inline cudaError_t cudaEventSynchronize(cudaEvent_t event) { return moecher_amd_event_synchronize(event); }
inline cudaError_t cudaEventQuery(cudaEvent_t event) { return moecher_amd_event_query(event); }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) { return moecher_amd_event_elapsed_time(ms, start, end); }

inline cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode = cudaStreamCaptureModeGlobal) { return moecher_amd_stream_begin_capture(stream, mode); }
inline cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph) { return moecher_amd_stream_end_capture(stream, pGraph); }
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph, cudaGraphNode_t* pErrorNode, char* pLogBuffer, size_t bufferSize) {
    return moecher_amd_graph_instantiate(pGraphExec, graph, pErrorNode, pLogBuffer, bufferSize);
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph, unsigned long long flags = 0) {
    (void)flags;
    return moecher_amd_graph_instantiate(pGraphExec, graph, nullptr, nullptr, 0);
}
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream = nullptr) { return moecher_amd_graph_launch(graphExec, stream); }
inline cudaError_t cudaGraphDestroy(cudaGraph_t graph) { return moecher_amd_graph_destroy(graph); }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec) { return moecher_amd_graph_exec_destroy(graphExec); }

inline cudaError_t cudaGetLastError() { return moecher_amd_get_last_error(); }
inline cudaError_t cudaPeekAtLastError() { return moecher_amd_peek_at_last_error(); }
inline const char* cudaGetErrorString(cudaError_t error) { return moecher_amd_get_error_string(error); }

template <typename T>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, T* entry) {
    (void)entry;
    if (attr) {
        *attr = {};
        attr->maxThreadsPerBlock = 1024;
        attr->maxDynamicSharedSizeBytes = 65536;
    }
    return cudaSuccess;
}
template <typename T>
inline cudaError_t cudaFuncSetAttribute(T* entry, cudaFuncAttribute attr, int value) {
    (void)entry; (void)attr; (void)value;
    return cudaSuccess;
}

#endif // MOECHER_AMD_CUDA_RUNTIME_H

