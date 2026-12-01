#include "amd_runtime.hpp"
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>

struct moecher_amd_blas_ctx {
    cudaStream_t stream = nullptr;
    cublasMath_t math_mode = CUBLAS_DEFAULT_MATH;
};

struct moecher_amd_blaslt_ctx {
    int dummy = 1;
};

struct moecher_amd_matmul_desc {
    cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    cudaDataType_t scale_type = CUDA_R_32F;
    cublasOperation_t transa = CUBLAS_OP_N;
    cublasOperation_t transb = CUBLAS_OP_N;
    const float* a_scale_ptr = nullptr;
    const float* b_scale_ptr = nullptr;
};

struct moecher_amd_matrix_layout {
    cudaDataType_t dtype = CUDA_R_16BF;
    uint64_t rows = 0;
    uint64_t cols = 0;
    int64_t ld = 0;
    int batch_count = 1;
    int64_t batch_stride = 0;
};

struct moecher_amd_matmul_pref {
    size_t max_workspace = 0;
};

namespace {

static const char* kAmdBlasHipSource = R"HIPSRC(
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

// Data type codes matching cublas_v2.h:
// 0 = F32, 2 = F16, 14 = BF16, 28 = FP8_E4M3

static __device__ __forceinline__ float load_elem_as_f32(const void* base, long long idx, int dtype) {
    if (dtype == 14) { // BF16
        uint16_t bits = reinterpret_cast<const uint16_t*>(base)[idx];
        uint32_t u = ((uint32_t)bits) << 16;
        return __builtin_bit_cast(float, u);
    } else if (dtype == 0) { // F32
        return reinterpret_cast<const float*>(base)[idx];
    } else if (dtype == 2) { // F16
        _Float16 h = reinterpret_cast<const _Float16*>(base)[idx];
        return (float)h;
    } else if (dtype == 28) { // FP8 E4M3
        uint8_t v = reinterpret_cast<const uint8_t*>(base)[idx];
        __nv_fp8_e4m3 fp8;
        fp8.__x = v;
        return (float)fp8;
    }
    return 0.0f;
}

static __device__ __forceinline__ __bf16 load_elem_as_bf16(const void* base, long long idx, int dtype) {
    if (dtype == 14) {
        return reinterpret_cast<const __bf16*>(base)[idx];
    }
    return (__bf16)load_elem_as_f32(base, idx, dtype);
}

static __device__ __forceinline__ void store_elem_from_f32(void* base, long long idx, int dtype, float val) {
    if (dtype == 14) { // BF16
        __nv_bfloat16 b(val);
        reinterpret_cast<uint16_t*>(base)[idx] = b.__x;
    } else if (dtype == 0) { // F32
        reinterpret_cast<float*>(base)[idx] = val;
    } else if (dtype == 2) { // F16
        reinterpret_cast<_Float16*>(base)[idx] = (_Float16)val;
    }
}

// ── Fast Coalesced Wave32 GEMV for Single-Token Decode (transa=OP_T, transb=OP_N, n=1, BF16) ──
// C[m] = alpha * (A[k, m]^T @ B[k]) + beta * C[m]
// Block: 256 threads = 8 Wave32 warps (8 output rows per block)
extern "C" __global__ void amd_blas_gemv_tn_bf16(
    const uint16_t* __restrict__ A, int lda,
    const uint16_t* __restrict__ B,
    void* __restrict__ C, int Ctype,
    int m, int k,
    float alpha, float beta)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 8 + warp_id;
    if (row >= m) return;

    const uint16_t* a_row = A + (long long)row * lda;
    float sum = 0.0f;

    const int k8 = k & ~7;
    for (int col = lane * 8; col < k8; col += 256) {
        uint4 va = *reinterpret_cast<const uint4*>(a_row + col);
        uint4 vb = *reinterpret_cast<const uint4*>(B + col);

        const uint16_t* pa = reinterpret_cast<const uint16_t*>(&va);
        const uint16_t* pb = reinterpret_cast<const uint16_t*>(&vb);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float fa = __builtin_bit_cast(float, ((uint32_t)pa[i]) << 16);
            float fb = __builtin_bit_cast(float, ((uint32_t)pb[i]) << 16);
            sum = __builtin_fmaf(fa, fb, sum);
        }
    }

    for (int col = k8 + lane; col < k; col += 32) {
        float fa = __builtin_bit_cast(float, ((uint32_t)a_row[col]) << 16);
        float fb = __builtin_bit_cast(float, ((uint32_t)B[col]) << 16);
        sum = __builtin_fmaf(fa, fb, sum);
    }

    // Wave32 reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }

    if (lane == 0) {
        float res = alpha * sum;
        if (beta != 0.0f) {
            res += beta * load_elem_as_f32(C, row, Ctype);
        }
        store_elem_from_f32(C, row, Ctype, res);
    }
}

// ── Tiled 64x64x32 RDNA 4 (gfx12) & RDNA 3 (gfx11) Hardware WMMA Matrix Core GEMM ──────────
// Block: 256 threads = 8 Wave32 warps arranged as 4 (M-warps: 4*16=64) x 2 (N-warps: 2*32=64)
// Each warp computes a 16x32 output tile (two 16x16 WMMA accumulators).
// Supports arbitrary M, N, K, OP_N/OP_T, strided batching (gridDim.z = batchCount), and mixed types.

#if defined(__gfx1200__) || defined(__gfx1201__)
typedef __bf16 wmma_bf16x8  __attribute__((ext_vector_type(8)));
typedef float  wmma_f32x8   __attribute__((ext_vector_type(8)));
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
typedef __bf16 wmma_bf16x16 __attribute__((ext_vector_type(16)));
typedef float  wmma_f32x8   __attribute__((ext_vector_type(8)));
#endif

extern "C" __global__ void amd_blas_wmma_gemm_strided_batched(
    int transa, int transb,
    int m, int n, int k,
    float alpha,
    const void* __restrict__ A_base, int Atype, int lda, long long strideA,
    const void* __restrict__ B_base, int Btype, int ldb, long long strideB,
    float beta,
    void* __restrict__ C_base, int Ctype, int ldc, long long strideC)
{
    const int batch_idx = blockIdx.z;
    const size_t elemA = (Atype == 0) ? 4 : ((Atype == 28) ? 1 : 2);
    const size_t elemB = (Btype == 0) ? 4 : ((Btype == 28) ? 1 : 2);
    const size_t elemC = (Ctype == 0) ? 4 : 2;

    const void* A = static_cast<const char*>(A_base) + (long long)batch_idx * strideA * (long long)elemA;
    const void* B = static_cast<const char*>(B_base) + (long long)batch_idx * strideB * (long long)elemB;
    void*       C = static_cast<char*>(C_base)       + (long long)batch_idx * strideC * (long long)elemC;

    const int block_m = blockIdx.x * 64;
    const int block_n = blockIdx.y * 64;
    const int tid     = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;    // 0..7
    const int lane    = tid & 31;    // 0..31

    const int warp_m = (warp_id & 3) * 16; // 0, 16, 32, 48
    const int warp_n = (warp_id >> 2) * 32; // 0, 32

    __shared__ alignas(16) __bf16 sA[64][40]; // [M_tile=64][K_tile=32 + 8 pad (16B aligned!)]
    __shared__ alignas(16) __bf16 sB[64][40]; // [N_tile=64][K_tile=32 + 8 pad (16B aligned!)]

#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    wmma_f32x8 acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    wmma_f32x8 acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#else
    float acc0[8] = {0,0,0,0,0,0,0,0};
    float acc1[8] = {0,0,0,0,0,0,0,0};
#endif

    const bool fast_tn_bf16 = (transa != 0) && (transb == 0) && (Atype == 14) && (Btype == 14) && ((lda & 7) == 0) && ((ldb & 7) == 0);

    for (int k0 = 0; k0 < k; k0 += 32) {
        if (fast_tn_bf16 && (k0 + 32 <= k)) {
            // Fast 128-bit (8 x BF16 = uint4) coalesced global loads: 256 threads = 64 rows x 4 uint4s (32 cols)!
            const int r  = tid >> 2;         // 0..63
            const int kk = (tid & 3) * 8;    // 0, 8, 16, 24
            const int gm = block_m + r;
            if (gm < m) {
                uint4 va = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(A) + (long long)(k0 + kk) + (long long)gm * lda);
                *reinterpret_cast<uint4*>(&sA[r][kk]) = va;
            } else {
                *reinterpret_cast<uint4*>(&sA[r][kk]) = make_uint4(0, 0, 0, 0);
            }
            const int gn = block_n + r;
            if (gn < n) {
                uint4 vb = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(B) + (long long)(k0 + kk) + (long long)gn * ldb);
                *reinterpret_cast<uint4*>(&sB[r][kk]) = vb;
            } else {
                *reinterpret_cast<uint4*>(&sB[r][kk]) = make_uint4(0, 0, 0, 0);
            }
        } else {
            // General scalar load path for arbitrary transpose / dtypes / tail K
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                int flat = tid + p * 256; // 0..2047
                int r = flat >> 5;        // 0..63
                int kk = flat & 31;       // 0..31
                int gm = block_m + r;
                int gk = k0 + kk;
                if (gm < m && gk < k) {
                    long long a_idx = (transa == 0) ? ((long long)gm + (long long)gk * lda)
                                                    : ((long long)gk + (long long)gm * lda);
                    sA[r][kk] = load_elem_as_bf16(A, a_idx, Atype);
                } else {
                    sA[r][kk] = (__bf16)0.0f;
                }

                int gn = block_n + r;
                if (gn < n && gk < k) {
                    long long b_idx = (transb == 0) ? ((long long)gk + (long long)gn * ldb)
                                                    : ((long long)gn + (long long)gk * ldb);
                    sB[r][kk] = load_elem_as_bf16(B, b_idx, Btype);
                } else {
                    sB[r][kk] = (__bf16)0.0f;
                }
            }
        }
        __syncthreads();

#if defined(__gfx1200__) || defined(__gfx1201__)
        const int rc = lane & 15;
        const int half_id = lane >> 4; // 0 or 1
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma_bf16x8 va, vb0, vb1;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                va[i]  = sA[warp_m + rc][ks + half_id * 8 + i];
                vb0[i] = sB[warp_n + rc][ks + half_id * 8 + i];
                vb1[i] = sB[warp_n + 16 + rc][ks + half_id * 8 + i];
            }
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb1, acc1);
        }
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        const int rc = lane & 15;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma_bf16x16 va, vb0, vb1;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                va[i]  = sA[warp_m + rc][ks + i];
                vb0[i] = sB[warp_n + rc][ks + i];
                vb1[i] = sB[warp_n + 16 + rc][ks + i];
            }
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb1, acc1);
        }
#else
        const int col_in_tile = lane & 15;
        const int half_id = lane >> 4;
        for (int i = 0; i < 8; ++i) {
            int row_in_tile = half_id * 8 + i;
            float s0 = 0.0f, s1 = 0.0f;
            for (int kk = 0; kk < 32; ++kk) {
                float fa = (float)sA[warp_m + row_in_tile][kk];
                s0 += fa * (float)sB[warp_n + col_in_tile][kk];
                s1 += fa * (float)sB[warp_n + 16 + col_in_tile][kk];
            }
            acc0[i] += s0;
            acc1[i] += s1;
        }
#endif
        __syncthreads();
    }

    // Write 16x32 tile results to column-major C[row + col * ldc]
    const int col_local = lane & 15;
    const int half_id   = lane >> 4;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        const int row_local = i * 2 + half_id;
#else
        const int row_local = half_id * 8 + i;
#endif
        const int gm = block_m + warp_m + row_local;
        if (gm < m) {
            const int gn0 = block_n + warp_n + col_local;
            if (gn0 < n) {
                long long c_idx0 = (long long)gm + (long long)gn0 * ldc;
                float v0 = alpha * acc0[i];
                if (beta != 0.0f) v0 += beta * load_elem_as_f32(C, c_idx0, Ctype);
                store_elem_from_f32(C, c_idx0, Ctype, v0);
            }
            const int gn1 = gn0 + 16;
            if (gn1 < n) {
                long long c_idx1 = (long long)gm + (long long)gn1 * ldc;
                float v1 = alpha * acc1[i];
                if (beta != 0.0f) v1 += beta * load_elem_as_f32(C, c_idx1, Ctype);
                store_elem_from_f32(C, c_idx1, Ctype, v1);
            }
        }
    }
}
)HIPSRC";

static std::once_flag g_blas_reg_once;

static void ensure_blas_registered() {
    std::call_once(g_blas_reg_once, []() {
        moecher_amd::register_module_source(
            moecher_amd::MOD_BLAS,
            "amd_blas_wmma",
            "amd_blas.hip",
            kAmdBlasHipSource,
            {});
    });
}

static float read_scalar_param(const void* ptr, cublasComputeType_t computeType) {
    if (!ptr) return 0.0f;
    if (computeType == CUBLAS_COMPUTE_16F || computeType == CUBLAS_COMPUTE_16F_PEDANTIC) {
        return static_cast<float>(*reinterpret_cast<const half*>(ptr));
    }
    return *reinterpret_cast<const float*>(ptr);
}

static cublasStatus_t dispatch_gemm(
    cudaStream_t stream,
    cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    float alpha,
    const void* A, cudaDataType_t Atype, int lda, long long strideA,
    const void* B, cudaDataType_t Btype, int ldb, long long strideB,
    float beta,
    void* C, cudaDataType_t Ctype, int ldc, long long strideC,
    int batchCount)
{
    if (m <= 0 || n <= 0 || k <= 0 || batchCount <= 0) return CUBLAS_STATUS_SUCCESS;
    ensure_blas_registered();

    // Fast path for M=1 decode (transa=OP_T, transb=OP_N, n=1, batchCount=1, BF16 inputs)
    if (batchCount == 1 && n == 1 && transa == CUBLAS_OP_T && transb == CUBLAS_OP_N &&
        Atype == CUDA_R_16BF && Btype == CUDA_R_16BF &&
        (Ctype == CUDA_R_16BF || Ctype == CUDA_R_32F || Ctype == CUDA_R_16F))
    {
        static void* s_gemv_fn = moecher_amd::resolve_kernel_by_c_name(moecher_amd::MOD_BLAS, "amd_blas_gemv_tn_bf16");
        if (!s_gemv_fn) return CUBLAS_STATUS_EXECUTION_FAILED;
        int ctype_i = static_cast<int>(Ctype);
        void* params[] = {
            (void*)&A, &lda,
            (void*)&B,
            &C, &ctype_i,
            &m, &k,
            &alpha, &beta
        };
        dim3 grid((static_cast<unsigned int>(m) + 7u) / 8u, 1u, 1u);
        dim3 block(256u, 1u, 1u);
        moecher_amd::launch_raw_kernel(s_gemv_fn, moecher_amd::make_launch_cfg(grid, block, 0, stream), params);
        return CUBLAS_STATUS_SUCCESS;
    }

    static void* s_wmma_fn = moecher_amd::resolve_kernel_by_c_name(moecher_amd::MOD_BLAS, "amd_blas_wmma_gemm_strided_batched");
    if (!s_wmma_fn) return CUBLAS_STATUS_EXECUTION_FAILED;

    int ta = (transa == CUBLAS_OP_N) ? 0 : 1;
    int tb = (transb == CUBLAS_OP_N) ? 0 : 1;
    int at = static_cast<int>(Atype);
    int bt = static_cast<int>(Btype);
    int ct = static_cast<int>(Ctype);

    void* params[] = {
        &ta, &tb,
        &m, &n, &k,
        &alpha,
        (void*)&A, &at, &lda, &strideA,
        (void*)&B, &bt, &ldb, &strideB,
        &beta,
        &C, &ct, &ldc, &strideC
    };
    dim3 grid(
        (static_cast<unsigned int>(m) + 63u) / 64u,
        (static_cast<unsigned int>(n) + 63u) / 64u,
        static_cast<unsigned int>(batchCount));
    dim3 block(256u, 1u, 1u);
    moecher_amd::launch_raw_kernel(s_wmma_fn, moecher_amd::make_launch_cfg(grid, block, 0, stream), params);
    return CUBLAS_STATUS_SUCCESS;
}

} // namespace

// ── Exported cuBLAS & cuBLASLt C API ───────────────────────────────────────────

extern "C" {

cublasStatus_t cublasCreate(cublasHandle_t* handle) {
    if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
    if (!moecher_amd::ensure_runtime_initialized()) return CUBLAS_STATUS_NOT_INITIALIZED;
    ensure_blas_registered();
    moecher_amd::resolve_kernel_by_c_name(moecher_amd::MOD_BLAS, "amd_blas_gemv_tn_bf16");
    moecher_amd::resolve_kernel_by_c_name(moecher_amd::MOD_BLAS, "amd_blas_wmma_gemm_strided_batched");
    *handle = new moecher_amd_blas_ctx();
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDestroy(cublasHandle_t handle) {
    delete handle;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetStream(cublasHandle_t handle, cudaStream_t streamId) {
    if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
    handle->stream = streamId;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetStream(cublasHandle_t handle, cudaStream_t* streamId) {
    if (!handle || !streamId) return CUBLAS_STATUS_INVALID_VALUE;
    *streamId = handle->stream;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode) {
    if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
    handle->math_mode = mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSgemm(
    cublasHandle_t handle,
    cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const float* alpha,
    const float* A, int lda,
    const float* B, int ldb,
    const float* beta,
    float* C, int ldc)
{
    cudaStream_t s = handle ? handle->stream : nullptr;
    return dispatch_gemm(
        s, transa, transb, m, n, k,
        alpha ? *alpha : 1.0f,
        A, CUDA_R_32F, lda, 0,
        B, CUDA_R_32F, ldb, 0,
        beta ? *beta : 0.0f,
        C, CUDA_R_32F, ldc, 0, 1);
}

cublasStatus_t cublasGemmEx(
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
    (void)algo;
    cudaStream_t s = handle ? handle->stream : nullptr;
    float a_val = read_scalar_param(alpha, computeType);
    float b_val = read_scalar_param(beta, computeType);
    return dispatch_gemm(s, transa, transb, m, n, k, a_val, A, Atype, lda, 0, B, Btype, ldb, 0, b_val, C, Ctype, ldc, 0, 1);
}

cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t handle,
    cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const void* alpha,
    const void* A, cudaDataType_t Atype, int lda, long long int strideA,
    const void* B, cudaDataType_t Btype, int ldb, long long int strideB,
    const void* beta,
    void* C, cudaDataType_t Ctype, int ldc, long long int strideC,
    int batchCount,
    cublasComputeType_t computeType,
    cublasGemmAlgo_t algo)
{
    (void)algo;
    cudaStream_t s = handle ? handle->stream : nullptr;
    float a_val = read_scalar_param(alpha, computeType);
    float b_val = read_scalar_param(beta, computeType);
    return dispatch_gemm(s, transa, transb, m, n, k, a_val, A, Atype, lda, strideA, B, Btype, ldb, strideB, b_val, C, Ctype, ldc, strideC, batchCount);
}

// ── cuBLASLt Implementation ────────────────────────────────────────────────────

cublasStatus_t cublasLtCreate(cublasLtHandle_t* lightHandle) {
    if (!lightHandle) return CUBLAS_STATUS_INVALID_VALUE;
    ensure_blas_registered();
    *lightHandle = new moecher_amd_blaslt_ctx();
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtDestroy(cublasLtHandle_t lightHandle) {
    delete lightHandle;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t* matmulDesc, cublasComputeType_t computeType, cudaDataType_t scaleType) {
    if (!matmulDesc) return CUBLAS_STATUS_INVALID_VALUE;
    auto* d = new moecher_amd_matmul_desc();
    d->compute_type = computeType;
    d->scale_type = scaleType;
    *matmulDesc = d;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t matmulDesc) {
    delete matmulDesc;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t matmulDesc, cublasLtMatmulDescAttributes_t attr, const void* buf, size_t sizeInBytes) {
    if (!matmulDesc || !buf) return CUBLAS_STATUS_INVALID_VALUE;
    (void)sizeInBytes;
    if (attr == CUBLASLT_MATMUL_DESC_TRANSA) matmulDesc->transa = *reinterpret_cast<const cublasOperation_t*>(buf);
    else if (attr == CUBLASLT_MATMUL_DESC_TRANSB) matmulDesc->transb = *reinterpret_cast<const cublasOperation_t*>(buf);
    else if (attr == CUBLASLT_MATMUL_DESC_A_SCALE_POINTER) matmulDesc->a_scale_ptr = *reinterpret_cast<const float* const*>(buf);
    else if (attr == CUBLASLT_MATMUL_DESC_B_SCALE_POINTER) matmulDesc->b_scale_ptr = *reinterpret_cast<const float* const*>(buf);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t* matLayout, cudaDataType type, uint64_t rows, uint64_t cols, int64_t ld) {
    if (!matLayout) return CUBLAS_STATUS_INVALID_VALUE;
    auto* l = new moecher_amd_matrix_layout();
    l->dtype = type;
    l->rows = rows;
    l->cols = cols;
    l->ld = ld;
    *matLayout = l;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t matLayout) {
    delete matLayout;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t matLayout, cublasLtMatrixLayoutAttribute_t attr, const void* buf, size_t sizeInBytes) {
    if (!matLayout || !buf) return CUBLAS_STATUS_INVALID_VALUE;
    (void)sizeInBytes;
    if (attr == CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT) matLayout->batch_count = *reinterpret_cast<const int*>(buf);
    else if (attr == CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET) matLayout->batch_stride = *reinterpret_cast<const int64_t*>(buf);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t* pref) {
    if (!pref) return CUBLAS_STATUS_INVALID_VALUE;
    *pref = new moecher_amd_matmul_pref();
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t pref) {
    delete pref;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t pref, cublasLtMatmulPreferenceAttributes_t attr, const void* buf, size_t sizeInBytes) {
    if (!pref || !buf) return CUBLAS_STATUS_INVALID_VALUE;
    (void)sizeInBytes;
    if (attr == CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES) pref->max_workspace = *reinterpret_cast<const size_t*>(buf);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulAlgoGetHeuristic(
    cublasLtHandle_t lightHandle,
    cublasLtMatmulDesc_t operationDesc,
    cublasLtMatrixLayout_t Adesc,
    cublasLtMatrixLayout_t Bdesc,
    cublasLtMatrixLayout_t Cdesc,
    cublasLtMatrixLayout_t Ddesc,
    cublasLtMatmulPreference_t preference,
    int requestedAlgoCount,
    cublasLtMatmulHeuristicResult_t heuristicResultsArray[],
    int* returnAlgoCount)
{
    (void)lightHandle; (void)operationDesc; (void)Adesc; (void)Bdesc; (void)Cdesc; (void)Ddesc; (void)preference;
    if (!returnAlgoCount) return CUBLAS_STATUS_INVALID_VALUE;
    if (requestedAlgoCount > 0 && heuristicResultsArray) {
        std::memset(&heuristicResultsArray[0], 0, sizeof(cublasLtMatmulHeuristicResult_t));
        heuristicResultsArray[0].state = CUBLAS_STATUS_SUCCESS;
        *returnAlgoCount = 1;
    } else {
        *returnAlgoCount = 0;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmul(
    cublasLtHandle_t lightHandle,
    cublasLtMatmulDesc_t computeDesc,
    const void* alpha,
    const void* A, cublasLtMatrixLayout_t Adesc,
    const void* B, cublasLtMatrixLayout_t Bdesc,
    const void* beta,
    const void* C, cublasLtMatrixLayout_t Cdesc,
    void* D, cublasLtMatrixLayout_t Ddesc,
    const cublasLtMatmulAlgo_t* algo,
    void* workspace,
    size_t workspaceSizeInBytes,
    cudaStream_t stream)
{
    (void)lightHandle; (void)algo; (void)workspace; (void)workspaceSizeInBytes; (void)Cdesc;
    if (!computeDesc || !Adesc || !Bdesc || !Ddesc) return CUBLAS_STATUS_INVALID_VALUE;
    if (C && D && C != D) {
        size_t elem = (Ddesc->dtype == CUDA_R_32F) ? 4 : 2;
        cudaMemcpyAsync(D, C, static_cast<size_t>(Ddesc->ld) * Ddesc->cols * elem, cudaMemcpyDeviceToDevice, stream);
    }
    int m = static_cast<int>(Ddesc->rows);
    int n = static_cast<int>(Ddesc->cols);
    int k = static_cast<int>((computeDesc->transa == CUBLAS_OP_N) ? Adesc->cols : Adesc->rows);
    float a_val = read_scalar_param(alpha, computeDesc->compute_type);
    float b_val = read_scalar_param(beta, computeDesc->compute_type);
    return dispatch_gemm(
        stream, computeDesc->transa, computeDesc->transb,
        m, n, k, a_val,
        A, Adesc->dtype, static_cast<int>(Adesc->ld), Adesc->batch_stride,
        B, Bdesc->dtype, static_cast<int>(Bdesc->ld), Bdesc->batch_stride,
        b_val,
        D, Ddesc->dtype, static_cast<int>(Ddesc->ld), Ddesc->batch_stride,
        Ddesc->batch_count);
}

} // extern "C"
