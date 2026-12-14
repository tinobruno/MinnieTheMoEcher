// test_cpu.cpp — Standalone Pure-CPU Backend Unit Test Suite (x86_64 AVX2/AVX-512 & SIMDe)

#include "../src/cpu/cpu_backend.h"
#include "../src/cpu/cpu_moe_experts.hpp"
#include "../src/cpu/igpu/x86_igpu.hpp"
#include "../src/cuda/activations.cuh"
#include "../src/cuda/vision_kernels.cuh"
#include "../src/cuda/qwen4_kernels.cuh"
#include "../src/cuda/qwen4_family_kernels.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_TRUE(cond, msg)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));   \
            return false;                                                            \
        }                                                                            \
    } while (0)

static float max_abs_diff(const float* a, const float* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (std::isnan(d) || std::isinf(d)) return 1e30f;
        if (d > m) m = d;
    }
    return m;
}

static bool test_runtime_and_cpuid() {
    cudaDeviceProp prop{};
    CHECK_TRUE(cudaGetDeviceProperties(&prop, 0) == cudaSuccess, "cudaGetDeviceProperties failed");
    size_t free_mem = 0, total_mem = 0;
    CHECK_TRUE(cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess, "cudaMemGetInfo failed");
    CHECK_TRUE(total_mem > (1ULL << 28), "total_mem should be > 256 MB");

    void* ptr = nullptr;
    CHECK_TRUE(cudaMalloc(&ptr, 4096) == cudaSuccess && ptr != nullptr, "cudaMalloc failed");
    CHECK_TRUE((reinterpret_cast<uintptr_t>(ptr) % 64) == 0, "cudaMalloc pointer must be 64-byte aligned");
    CHECK_TRUE(cudaMemset(ptr, 0xAB, 4096) == cudaSuccess, "cudaMemset failed");
    CHECK_TRUE(static_cast<uint8_t*>(ptr)[123] == 0xAB, "cudaMemset byte mismatch");
    CHECK_TRUE(cudaFree(ptr) == cudaSuccess, "cudaFree failed");

    std::printf("[PASS] Runtime & Device Info: '%s' | Threads=%d | AVX512-VNNI=%s | RAM=%.1f GB\n",
                prop.name,
                prop.multiProcessorCount,
                moecher::cpu_moe::CpuMoEExpertPool::instance().has_avx512_vnni() ? "YES" : "NO",
                (double)total_mem / (1024.0 * 1024.0 * 1024.0));
    return true;
}

static bool test_cublas_gemm_avx2() {
    cublasHandle_t handle = nullptr;
    CHECK_TRUE(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS, "cublasCreate failed");

    const int M = 96, N = 7, K = 128;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // Test fast OP_T x OP_N path (row-major weight projection) in FP32 and BF16
    std::vector<float> A_f((size_t)M * K), B_f((size_t)N * K), C_f((size_t)M * N, 0.0f), C_ref((size_t)M * N, 0.0f);
    std::vector<__nv_bfloat16> A_bf((size_t)M * K), B_bf((size_t)N * K), C_bf((size_t)M * N);
    for (size_t i = 0; i < A_f.size(); ++i) { A_f[i] = dist(rng); A_bf[i] = __nv_bfloat16::from_float(A_f[i]); }
    for (size_t i = 0; i < B_f.size(); ++i) { B_f[i] = dist(rng); B_bf[i] = __nv_bfloat16::from_float(B_f[i]); }

    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < M; ++i) {
            double s = 0.0;
            for (int p = 0; p < K; ++p) s += (double)A_f[(size_t)i * K + p] * (double)B_f[(size_t)j * K + p];
            C_ref[(size_t)j * M + i] = (float)s;
        }
    }

    float alpha = 1.0f, beta = 0.0f;
    CHECK_TRUE(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha,
                            A_f.data(), CUDA_R_32F, K, B_f.data(), CUDA_R_32F, K,
                            &beta, C_f.data(), CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS,
               "cublasGemmEx FP32 failed");
    float err_f32 = max_abs_diff(C_f.data(), C_ref.data(), C_f.size());
    CHECK_TRUE(err_f32 < 1e-4f, "cublasGemmEx FP32 error too large");

    CHECK_TRUE(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha,
                            A_bf.data(), CUDA_R_16BF, K, B_bf.data(), CUDA_R_16BF, K,
                            &beta, C_bf.data(), CUDA_R_16BF, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS,
               "cublasGemmEx BF16 failed");
    float max_bf_err = 0.0f;
    for (size_t i = 0; i < C_bf.size(); ++i) {
        max_bf_err = std::max(max_bf_err, std::fabs(C_bf[i].to_float() - C_ref[i]));
    }
    CHECK_TRUE(max_bf_err < 3e-2f, "cublasGemmEx BF16 error too large");

    cublasDestroy(handle);
    std::printf("[PASS] Multithreaded AVX2 cublasGemmEx (FP32 max_err=%.2e, BF16 max_err=%.2e)\n", err_f32, max_bf_err);
    return true;
}

static bool test_quantized_projections() {
    using namespace moecher::qwen4;
    const int M = 3, N = 64, K = 256;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    std::vector<float> X((size_t)M * K);
    for (float& v : X) v = dist(rng);

    std::vector<uint8_t> X_q8_1((size_t)M * qf4_q8_1_bytes(K));
    qf4_quantize_q8_1_cuda(X.data(), X_q8_1.data(), M * K);

    // Build synthetic Q8_0 weight matrix [N, K], convert to Q4_0 and Q2_K, and test projections
    const size_t q8_0_rb = qf4_ggml_row_bytes(QWEN4_GGML_TYPE_Q8_0, K);
    const size_t q4_0_rb = qf4_ggml_row_bytes(QWEN4_GGML_TYPE_Q4_0, K);
    const size_t q2_k_rb = qf4_ggml_row_bytes(QWEN4_GGML_TYPE_Q2_K, K);

    std::vector<uint8_t> W_q8_0((size_t)N * q8_0_rb);
    std::vector<float>   W_f32((size_t)N * K);

    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < K / 32; ++b) {
            uint8_t* blk = W_q8_0.data() + (size_t)r * q8_0_rb + (size_t)b * 34;
            float d = 0.005f;
            uint16_t d_h = moecher::cpu_moe::cpu_fp32_to_fp16(d);
            std::memcpy(blk, &d_h, 2);
            for (int j = 0; j < 32; ++j) {
                int q = (int)((r * 7 + b * 13 + j * 5) % 121) - 60;
                blk[2 + j] = (uint8_t)(int8_t)q;
                W_f32[(size_t)r * K + b * 32 + j] = (float)q * d;
            }
        }
    }

    std::vector<float> Y_ref((size_t)M * N, 0.0f), Y_q8((size_t)M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < N; ++r) {
            float s = 0.0f;
            for (int c = 0; c < K; ++c) s += W_f32[(size_t)r * K + c] * X[(size_t)m * K + c];
            Y_ref[(size_t)m * N + r] = s;
        }
    }

    qf4_project_batchM_cuda(QWEN4_GGML_TYPE_Q8_0, W_q8_0.data(), X.data(), X_q8_1.data(), Y_q8.data(), M, N, K);
    float err_q8 = max_abs_diff(Y_q8.data(), Y_ref.data(), Y_ref.size());
    CHECK_TRUE(err_q8 < 2e-2f, "Q8_0 projection error too high");

    std::vector<uint8_t> W_q4_0((size_t)N * q4_0_rb);
    std::vector<uint8_t> W_q2_k((size_t)N * q2_k_rb);
    qf4_quantize_q8_0_to_q4_0_cuda(W_q8_0.data(), W_q4_0.data(), N, K);
    qf4_quantize_q8_0_to_q2_k_cuda(W_q8_0.data(), W_q2_k.data(), N, K);

    std::vector<float> Y_q4((size_t)M * N, 0.0f), Y_q2((size_t)M * N, 0.0f);
    qf4_project_batchM_cuda(QWEN4_GGML_TYPE_Q4_0, W_q4_0.data(), X.data(), X_q8_1.data(), Y_q4.data(), M, N, K);
    qf4_project_batchM_cuda(QWEN4_GGML_TYPE_Q2_K, W_q2_k.data(), X.data(), X_q8_1.data(), Y_q2.data(), M, N, K);
    float err_q4 = max_abs_diff(Y_q4.data(), Y_ref.data(), Y_ref.size());
    float err_q2 = max_abs_diff(Y_q2.data(), Y_ref.data(), Y_ref.size());
    CHECK_TRUE(err_q4 < 0.25f, "Q4_0 re-quantized projection error too high");
    CHECK_TRUE(err_q2 < 0.65f, "Q2_K re-quantized projection error too high");

    // Test MXFP4 quantize + GEMV roundtrip
    std::vector<__nv_bfloat16> x_bf(K), w_bf((size_t)N * K), y_fp4_bf(N);
    for (int i = 0; i < K; ++i) x_bf[i] = __nv_bfloat16::from_float(X[i]);
    for (size_t i = 0; i < w_bf.size(); ++i) w_bf[i] = __nv_bfloat16::from_float(W_f32[i]);
    std::vector<uint8_t> w_fp4((size_t)N * (K / 2)), w_e8m0((size_t)N * (K / 32));
    quantize_bf16_to_fp4_e2m1_cuda(w_fp4.data(), w_e8m0.data(), w_bf.data(), N, K);
    gemv_fp4_cuda(y_fp4_bf.data(), x_bf.data(), w_fp4.data(), w_e8m0.data(), N, K);
    float err_fp4 = 0.0f;
    for (int r = 0; r < N; ++r) err_fp4 = std::max(err_fp4, std::fabs(y_fp4_bf[r].to_float() - Y_ref[r]));
    CHECK_TRUE(err_fp4 < 0.35f, "MXFP4 GEMV roundtrip error too high");

    std::printf("[PASS] Quantized Projections (Q8_0=%.3f, Q4_0=%.3f, Q2_K=%.3f, MXFP4=%.3f)\n",
                err_q8, err_q4, err_q2, err_fp4);
    return true;
}

static bool test_all_k_and_iq_dots() {
    using namespace moecher::qwen4;
    using namespace moecher::cpu_moe;
    const int M = 2, N = 32, K = 256;
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> xdist(-0.3f, 0.3f);

    std::vector<float> X((size_t)M * K);
    for (float& v : X) v = xdist(rng);
    std::vector<uint8_t> X_q8_1((size_t)M * qf4_q8_1_bytes(K));
    qf4_quantize_q8_1_cuda(X.data(), X_q8_1.data(), M * K);

    // Dequantize X_q8_1 back to exact quantized X_ref so dot-product error measures ONLY weight kernel exactness!
    const auto* xq8 = reinterpret_cast<const block_q8_1*>(X_q8_1.data());
    std::vector<float> X_qref((size_t)M * K);
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < K / 32; ++b) {
            const auto& blk = xq8[(size_t)m * (K / 32) + b];
            float d8 = cpu_fp16_to_fp32(blk.data.data.d);
            for (int j = 0; j < 32; ++j) X_qref[(size_t)m * K + b * 32 + j] = d8 * (float)blk.qs[j];
        }
    }

    const uint16_t h_d    = cpu_fp32_to_fp16(0.0025f);
    const uint16_t h_dmin = cpu_fp32_to_fp16(0.001f);
    const int types[] = {11 /*Q3_K*/, 12 /*Q4_K*/, 13 /*Q5_K*/, 14 /*Q6_K*/, 17 /*IQ2_XS*/, 18 /*IQ3_XXS*/, 20 /*IQ4_NL*/};

    for (int ty : types) {
        const size_t rb = qf4_ggml_row_bytes(ty, K);
        std::vector<uint8_t> W((size_t)N * rb, 0);
        for (size_t i = 0; i < W.size(); ++i) W[i] = (uint8_t)(rng() & 0xFFu);

        for (int r = 0; r < N; ++r) {
            uint8_t* row = W.data() + (size_t)r * rb;
            if (ty == 11) {
                auto* b = reinterpret_cast<block_q3_K*>(row);
                b->d = h_d;
            } else if (ty == 12) {
                auto* b = reinterpret_cast<block_q4_K*>(row);
                b->data.data.d = h_d; b->data.data.dmin = h_dmin;
            } else if (ty == 13) {
                auto* b = reinterpret_cast<block_q5_K*>(row);
                b->data.data.d = h_d; b->data.data.dmin = h_dmin;
            } else if (ty == 14) {
                auto* b = reinterpret_cast<block_q6_K*>(row);
                b->d = h_d;
            } else if (ty == 17) {
                auto* b = reinterpret_cast<block_iq2_xs*>(row);
                b->d = h_d;
                for (int q = 0; q < 32; ++q) b->qs[q] &= 0xFEFFu; // keep 7-bit sign index in [0..127]
            } else if (ty == 18) {
                auto* b = reinterpret_cast<block_iq3_xxs*>(row);
                b->d = h_d;
            } else if (ty == 20) {
                auto* b = reinterpret_cast<block_iq4_nl*>(row);
                for (int sb = 0; sb < K / 32; ++sb) b[sb].d = h_d;
            }
        }

        std::vector<uint16_t> W_bf16((size_t)N * K);
        qf4_dequant_to_bf16_cuda(ty, W.data(), W_bf16.data(), N, K);

        std::vector<float> Y_got((size_t)M * N, 0.0f), Y_ref((size_t)M * N, 0.0f);
        qf4_project_batchM_cuda(ty, W.data(), X.data(), X_q8_1.data(), Y_got.data(), M, N, K);
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < N; ++r) {
                float s = 0.0f;
                for (int c = 0; c < K; ++c) s += cpu_bf16_to_fp32(W_bf16[(size_t)r * K + c]) * X_qref[(size_t)m * K + c];
                Y_ref[(size_t)m * N + r] = s;
            }
        }
        float err = max_abs_diff(Y_got.data(), Y_ref.data(), Y_ref.size());
        float max_ref = 1.0f;
        for (float v : Y_ref) max_ref = std::max(max_ref, std::fabs(v));
        float rel_err = err / max_ref;
        if (!(rel_err < 5e-3f)) {
            std::fprintf(stderr, "[FAIL] GGML type %d (%s) abs_err=%.4f rel_err=%.4e\n", ty, qf4_ggml_type_name(ty), err, rel_err);
            return false;
        }
    }
    std::printf("[PASS] K-Quant & IQ Block-Dot Exactness (Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XS, IQ3_XXS, IQ4_NL)\n");
    return true;
}

static bool test_qwen4_family_gdn_and_moe() {
    using namespace moecher::qwen4;
    Qf4Dims d{};
    d.hidden_size      = 128;
    d.hc_count         = 4;
    d.hc_lowrank       = 32;
    d.gdn_k_heads      = 2;
    d.gdn_v_heads      = 4;
    d.gdn_head_dim     = 128;
    d.gdn_sigmoid_gate = false;
    d.moe_inter        = 64;
    d.shared_inter     = 64;
    d.n_experts        = 16;
    d.top_k            = 4;

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);

    const int M = 3;
    const int qkv_dim = d.gdn_qkv_dim();
    const int v_dim   = d.gdn_v_dim();

    std::vector<float> X((size_t)M * d.hidden_size);
    std::vector<float> w_qkv((size_t)qkv_dim * d.hidden_size);
    std::vector<float> w_z((size_t)v_dim * d.hidden_size);
    std::vector<uint16_t> w_a((size_t)d.gdn_v_heads * d.hidden_size);
    std::vector<uint16_t> w_b((size_t)d.gdn_v_heads * d.hidden_size);
    std::vector<float> w_conv((size_t)qkv_dim * 4);
    std::vector<float> ssm_a(d.gdn_v_heads, -0.25f), dt_bias(d.gdn_v_heads, 0.1f), ssm_norm(d.gdn_head_dim, 1.0f);
    std::vector<float> w_out((size_t)d.hidden_size * v_dim);

    for (float& v : X) v = dist(rng);
    for (float& v : w_qkv) v = dist(rng);
    for (float& v : w_z) v = dist(rng);
    for (uint16_t& v : w_a) v = __nv_bfloat16::from_float(dist(rng)).__x;
    for (uint16_t& v : w_b) v = __nv_bfloat16::from_float(dist(rng)).__x;
    for (float& v : w_conv) v = dist(rng);
    for (float& v : w_out) v = dist(rng);

    // Compare batched M=3 GDN forward (+ m=0/m=1 state snapshots) against 3 sequential M=1 decode steps!
    std::vector<float> conv_batch(3 * qkv_dim, 0.0f), conv_seq(3 * qkv_dim, 0.0f);
    std::vector<float> conv_m0(3 * qkv_dim, 0.0f), conv_m1(3 * qkv_dim, 0.0f);
    const size_t ssm_elems = (size_t)d.gdn_v_heads * d.gdn_head_dim * d.gdn_head_dim;
    std::vector<float> ssm_batch(ssm_elems, 0.0f), ssm_seq(ssm_elems, 0.0f);
    std::vector<float> ssm_m0(ssm_elems, 0.0f), ssm_m1(ssm_elems, 0.0f);
    std::vector<float> y_batch((size_t)M * d.hidden_size, 0.0f), y_seq((size_t)M * d.hidden_size, 0.0f);
    std::vector<float> scratch((size_t)M * (3 * qkv_dim + 2 * v_dim + 64), 0.0f);

    qf4_gdn_forward_batchM_cuda(
        d, X.data(), nullptr,
        w_qkv.data(), QWEN4_GGML_TYPE_F32, w_z.data(), QWEN4_GGML_TYPE_F32,
        w_a.data(), w_b.data(), w_conv.data(), ssm_a.data(), dt_bias.data(), ssm_norm.data(),
        w_out.data(), QWEN4_GGML_TYPE_F32,
        conv_batch.data(), ssm_batch.data(), y_batch.data(), scratch.data(), nullptr,
        M, 1e-6f, nullptr,
        conv_m0.data(), ssm_m0.data(), conv_m1.data(), ssm_m1.data());

    float err_m0_ssm = 0.0f, err_m1_ssm = 0.0f;
    for (int m = 0; m < M; ++m) {
        qf4_gdn_forward_batchM_cuda(
            d, X.data() + (size_t)m * d.hidden_size, nullptr,
            w_qkv.data(), QWEN4_GGML_TYPE_F32, w_z.data(), QWEN4_GGML_TYPE_F32,
            w_a.data(), w_b.data(), w_conv.data(), ssm_a.data(), dt_bias.data(), ssm_norm.data(),
            w_out.data(), QWEN4_GGML_TYPE_F32,
            conv_seq.data(), ssm_seq.data(), y_seq.data() + (size_t)m * d.hidden_size, scratch.data(), nullptr,
            1, 1e-6f);
        if (m == 0) err_m0_ssm = max_abs_diff(ssm_m0.data(), ssm_seq.data(), ssm_elems);
        if (m == 1) err_m1_ssm = max_abs_diff(ssm_m1.data(), ssm_seq.data(), ssm_elems);
    }

    float err_gdn_y   = max_abs_diff(y_batch.data(), y_seq.data(), y_batch.size());
    float err_gdn_ssm = max_abs_diff(ssm_batch.data(), ssm_seq.data(), ssm_elems);
    CHECK_TRUE(err_gdn_y < 1e-5f && err_gdn_ssm < 1e-5f, "QF4 GDN batched vs sequential mismatch");
    CHECK_TRUE(err_m0_ssm < 1e-6f && err_m1_ssm < 1e-6f, "QF4 GDN speculative m0/m1 snapshot mismatch");

    // Verify Top-K router normalization
    std::vector<uint16_t> gate_inp((size_t)d.n_experts * d.hidden_size);
    for (uint16_t& v : gate_inp) v = __nv_bfloat16::from_float(dist(rng)).__x;
    std::vector<float> logits(d.n_experts);
    std::vector<int32_t> top_idx(d.top_k);
    std::vector<float> top_w(d.top_k);
    qf4_router_topk_batchM_cuda(d, gate_inp.data(), QWEN4_GGML_TYPE_BF16, nullptr, QWEN4_GGML_TYPE_BF16, X.data(), logits.data(), top_idx.data(), top_w.data(), nullptr, 1);
    float w_sum = 0.0f;
    for (int k = 0; k < d.top_k; ++k) {
        CHECK_TRUE(top_idx[k] >= 0 && top_idx[k] < d.n_experts, "Invalid routed expert index");
        w_sum += top_w[k];
    }
    CHECK_TRUE(std::fabs(w_sum - 1.0f) < 1e-5f, "Router top-k weights must sum to 1.0");

    std::printf("[PASS] Qwen4 Family GDN + Snapshots + Router (y_err=%.2e, ssm_err=%.2e, w_sum=%.6f)\n",
                err_gdn_y, err_gdn_ssm, w_sum);
    return true;
}

static bool test_nemotron_mamba2_and_deepseek_sinkhorn() {
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    // 1. Nemotron Mamba-2 batched (M=2) vs 2 sequential (M=1) steps
    const int num_heads = 8, head_dim = 64, M = 2;
    const int inter = num_heads * head_dim;          // 512
    const int conv_ch = inter + 2048;                // 2560
    const int in_stride = inter + conv_ch + num_heads; // 3080

    std::vector<__nv_bfloat16> in_proj((size_t)M * in_stride);
    std::vector<__nv_bfloat16> conv_w((size_t)conv_ch * 4), conv_b(conv_ch);
    std::vector<__nv_bfloat16> cs_batch((size_t)conv_ch * 4), cs_seq((size_t)conv_ch * 4);
    std::vector<__nv_bfloat16> A_log(num_heads), D(num_heads), dt_bias(num_heads), norm_w(inter);
    std::vector<float> ssm_batch((size_t)inter * 128, 0.0f), ssm_seq((size_t)inter * 128, 0.0f);
    std::vector<__nv_bfloat16> out_batch((size_t)M * inter), out_seq((size_t)M * inter);

    for (auto& v : in_proj) v = __nv_bfloat16::from_float(dist(rng));
    for (auto& v : conv_w)  v = __nv_bfloat16::from_float(dist(rng));
    for (auto& v : conv_b)  v = __nv_bfloat16::from_float(dist(rng));
    for (size_t i = 0; i < cs_batch.size(); ++i) cs_batch[i] = cs_seq[i] = __nv_bfloat16::from_float(dist(rng));
    for (int h = 0; h < num_heads; ++h) {
        A_log[h]   = __nv_bfloat16::from_float(-1.0f);
        D[h]       = __nv_bfloat16::from_float(0.5f);
        dt_bias[h] = __nv_bfloat16::from_float(0.1f);
    }
    for (auto& v : norm_w) v = __nv_bfloat16::from_float(1.0f);

    mamba2_nemotron_step_batch_cuda(
        out_batch.data(), in_proj.data(), conv_w.data(), conv_b.data(), cs_batch.data(),
        A_log.data(), D.data(), dt_bias.data(), norm_w.data(), ssm_batch.data(),
        nullptr, nullptr, M, 1e-5f, 0, num_heads, head_dim);

    for (int m = 0; m < M; ++m) {
        mamba2_nemotron_step_cuda(
            out_seq.data() + (size_t)m * inter,
            in_proj.data() + (size_t)m * in_stride,
            conv_w.data(), conv_b.data(), cs_seq.data(),
            A_log.data(), D.data(), dt_bias.data(), norm_w.data(), ssm_seq.data(),
            nullptr, nullptr, 1e-5f, 0, num_heads, head_dim);
    }

    float max_m2_err = 0.0f;
    for (size_t i = 0; i < out_batch.size(); ++i) {
        max_m2_err = std::max(max_m2_err, std::fabs(out_batch[i].to_float() - out_seq[i].to_float()));
    }
    CHECK_TRUE(max_m2_err < 1e-5f, "Nemotron Mamba-2 batched vs sequential mismatch");

    // 2. DeepSeek HC Sinkhorn doubly-stochastic check
    const int hc = 4;
    const int mix_sz = (2 + hc) * hc;
    std::vector<float> mixes(mix_sz, 0.2f), base(mix_sz, 0.1f), scale = {1.0f, 1.0f, 1.0f};
    std::vector<float> pre(hc), post(hc), comb(hc * hc);
    hc_split_sinkhorn_cuda(pre.data(), post.data(), comb.data(), mixes.data(), scale.data(), base.data(), hc, 10, 1e-6f);
    for (int r = 0; r < hc; ++r) {
        float rs = 0.0f, cs = 0.0f;
        for (int c = 0; c < hc; ++c) { rs += comb[r * hc + c]; cs += comb[c * hc + r]; }
        CHECK_TRUE(std::fabs(rs - 1.0f) < 1e-3f && std::fabs(cs - 1.0f) < 1e-3f, "Sinkhorn matrix not doubly stochastic");
    }

    std::printf("[PASS] Nemotron Mamba-2 SSM & DeepSeek HC Sinkhorn (m2_err=%.2e)\n", max_m2_err);
    return true;
}

static bool test_multi_token_prefill_tiling_and_moe() {
    using namespace moecher::qwen4;
    namespace cm = moecher::cpu_moe;

    // M = 39 exercises L2 M_BLOCK=32 + <4> + <2> + <1> register tiles simultaneously!
    const int M = 39, N = 36, K = 256;
    std::mt19937 rng(20261214);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    std::vector<float> X((size_t)M * K);
    for (float& v : X) v = dist(rng);
    std::vector<uint8_t> X_q8((size_t)M * qf4_q8_1_bytes(K));
    qf4_quantize_q8_1_cuda(X.data(), X_q8.data(), M * K);

    const uint16_t h_d    = cm::cpu_fp32_to_fp16(0.002f);
    const uint16_t h_dmin = cm::cpu_fp32_to_fp16(0.001f);
    const int all_types[] = {
        0 /*F32*/, 30 /*BF16*/, 8 /*Q8_0*/, 2 /*Q4_0*/, 42 /*Q2_0*/,
        10 /*Q2_K*/, 11 /*Q3_K*/, 12 /*Q4_K*/, 13 /*Q5_K*/, 14 /*Q6_K*/,
        16 /*IQ2_XXS*/, 17 /*IQ2_XS*/, 22 /*IQ2_S*/, 18 /*IQ3_XXS*/,
        21 /*IQ3_S*/, 20 /*IQ4_NL*/, 23 /*IQ4_XS*/, 29 /*IQ1_M*/
    };

    float worst_tile_err = 0.0f;
    for (int ty : all_types) {
        const size_t rb = qf4_ggml_row_bytes(ty, K);
        std::vector<uint8_t> W((size_t)N * rb, 0);
        if (ty == 0) {
            float* wf = reinterpret_cast<float*>(W.data());
            for (int i = 0; i < N * K; ++i) wf[i] = dist(rng);
        } else if (ty == 30) {
            uint16_t* wb = reinterpret_cast<uint16_t*>(W.data());
            for (int i = 0; i < N * K; ++i) wb[i] = __nv_bfloat16::from_float(dist(rng)).__x;
        } else {
            for (size_t i = 0; i < W.size(); ++i) W[i] = (uint8_t)(rng() & 0xFFu);
            for (int r = 0; r < N; ++r) {
                uint8_t* row = W.data() + (size_t)r * rb;
                if (ty == 8) {
                    auto* b = reinterpret_cast<cm::block_q8_0*>(row);
                    for (int sb = 0; sb < K / 32; ++sb) b[sb].d = h_d;
                } else if (ty == 2) {
                    auto* b = reinterpret_cast<cm::block_q4_0*>(row);
                    for (int sb = 0; sb < K / 32; ++sb) b[sb].d = h_d;
                } else if (ty == 42) {
                    auto* b = reinterpret_cast<cm::block_q2_0*>(row);
                    for (int sb = 0; sb < K / 64; ++sb) b[sb].d = h_d;
                } else if (ty == 20) {
                    auto* b = reinterpret_cast<cm::block_iq4_nl*>(row);
                    for (int sb = 0; sb < K / 32; ++sb) b[sb].d = h_d;
                } else if (ty == 10) {
                    auto* b = reinterpret_cast<cm::block_q2_K*>(row);
                    b->data.data.d = h_d; b->data.data.dmin = h_dmin;
                } else if (ty == 11) {
                    reinterpret_cast<cm::block_q3_K*>(row)->d = h_d;
                } else if (ty == 12) {
                    auto* b = reinterpret_cast<cm::block_q4_K*>(row);
                    b->data.data.d = h_d; b->data.data.dmin = h_dmin;
                } else if (ty == 13) {
                    auto* b = reinterpret_cast<cm::block_q5_K*>(row);
                    b->data.data.d = h_d; b->data.data.dmin = h_dmin;
                } else if (ty == 14) {
                    reinterpret_cast<cm::block_q6_K*>(row)->d = h_d;
                } else if (ty == 16) {
                    reinterpret_cast<cm::block_iq2_xxs*>(row)->d = h_d;
                } else if (ty == 17) {
                    auto* b = reinterpret_cast<cm::block_iq2_xs*>(row);
                    b->d = h_d;
                    for (int q = 0; q < 32; ++q) b->qs[q] &= 0xFEFFu;
                } else if (ty == 22) {
                    reinterpret_cast<cm::block_iq2_s*>(row)->d = h_d;
                } else if (ty == 18) {
                    reinterpret_cast<cm::block_iq3_xxs*>(row)->d = h_d;
                } else if (ty == 21) {
                    reinterpret_cast<cm::block_iq3_s*>(row)->d = h_d;
                } else if (ty == 23) {
                    reinterpret_cast<cm::block_iq4_xs*>(row)->d = h_d;
                } else if (ty == 29) {
                    auto* b = reinterpret_cast<cm::block_iq1_m*>(row);
                    uint16_t* sc = reinterpret_cast<uint16_t*>(b->scales);
                    sc[0] = (uint16_t)((sc[0] & 0x0FFFu) | ((h_d & 0x000Fu) << 12));
                    sc[1] = (uint16_t)((sc[1] & 0x0FFFu) | ((h_d & 0x00F0u) <<  8));
                    sc[2] = (uint16_t)((sc[2] & 0x0FFFu) | ((h_d & 0x0F00u) <<  4));
                    sc[3] = (uint16_t)((sc[3] & 0x0FFFu) | ((h_d & 0xF000u) <<  0));
                }
            }
        }

        std::vector<float> Y_batch((size_t)M * N, 0.0f), Y_single((size_t)M * N, 0.0f);
        const size_t q8_stride = qf4_q8_1_bytes(K);
        qf4_project_batchM_cuda(ty, W.data(), X.data(), X_q8.data(), Y_batch.data(), M, N, K);
        for (int m = 0; m < M; ++m) {
            qf4_project_cuda(ty, W.data(), X.data() + (size_t)m * K, X_q8.data() + (size_t)m * q8_stride,
                             Y_single.data() + (size_t)m * N, N, K);
        }
        float diff = max_abs_diff(Y_batch.data(), Y_single.data(), Y_batch.size());
        worst_tile_err = std::max(worst_tile_err, diff);
        if (!(diff < 1e-4f)) {
            std::fprintf(stderr, "[FAIL] Multi-token tile mismatch on type %d (%s): diff=%.6e\n",
                         ty, qf4_ggml_type_name(ty), diff);
            return false;
        }
    }

    // Verify grouped multi-token MoE prefill tiles (Stage 0 prefill_px256_ + Stage 1/2 nt=1,2,4,7 + IQ2_XS/IQ3_XXS!)
    Qf4Dims d{};
    d.hidden_size = 256;
    d.moe_inter   = 256;
    d.n_experts   = 4;
    d.top_k       = 2;
    const int M_moe = 21; // > 16 to exercise prefill Stage-0 parallel token packing + batch_m > 16 Stage-2 path!
    const size_t g_bytes = (size_t)d.moe_inter   * qf4_ggml_row_bytes(17 /*IQ2_XS*/,  d.hidden_size);
    const size_t u_bytes = (size_t)d.moe_inter   * qf4_ggml_row_bytes(17 /*IQ2_XS*/,  d.hidden_size);
    const size_t d_bytes = (size_t)d.hidden_size * qf4_ggml_row_bytes(18 /*IQ3_XXS*/, d.moe_inter);
    const size_t blob_bytes = g_bytes + u_bytes + d_bytes;

    std::vector<uint8_t> exp_blobs((size_t)d.n_experts * blob_bytes, 0);
    for (size_t i = 0; i < exp_blobs.size(); ++i) exp_blobs[i] = (uint8_t)(rng() & 0xFFu);
    for (int e = 0; e < d.n_experts; ++e) {
        uint8_t* ep = exp_blobs.data() + (size_t)e * blob_bytes;
        for (int r = 0; r < d.moe_inter; ++r) {
            auto* bg = reinterpret_cast<cm::block_iq2_xs*>(ep + (size_t)r * sizeof(cm::block_iq2_xs));
            auto* bu = reinterpret_cast<cm::block_iq2_xs*>(ep + g_bytes + (size_t)r * sizeof(cm::block_iq2_xs));
            bg->d = h_d; bu->d = h_d;
            for (int q = 0; q < 32; ++q) { bg->qs[q] &= 0xFEFFu; bu->qs[q] &= 0xFEFFu; }
        }
        for (int r = 0; r < d.hidden_size; ++r) {
            reinterpret_cast<cm::block_iq3_xxs*>(ep + g_bytes + u_bytes + (size_t)r * sizeof(cm::block_iq3_xxs))->d = h_d;
        }
    }

    std::vector<Qf4MoETileTask> grouped_tiles(4), single_tiles;
    const int counts[4] = {7, 4, 2, 1};
    int cur_tok = 0;
    for (int e = 0; e < 4; ++e) {
        grouped_tiles[e] = Qf4MoETileTask{};
        grouped_tiles[e].blob_idx = e;
        grouped_tiles[e].n_toks   = counts[e];
        for (int j = 0; j < counts[e]; ++j) {
            int tid = (cur_tok * 3 + j) % M_moe;
            float w = 0.15f + 0.1f * (float)j;
            grouped_tiles[e].tok_idx[j] = tid;
            grouped_tiles[e].tok_w[j]   = w;

            Qf4MoETileTask st{};
            st.blob_idx   = e;
            st.n_toks     = 1;
            st.tok_idx[0] = tid;
            st.tok_w[0]   = w;
            single_tiles.push_back(st);
        }
        cur_tok += counts[e];
    }

    std::vector<float> out_grouped((size_t)M_moe * d.hidden_size, 0.0f);
    std::vector<float> out_single((size_t)M_moe * d.hidden_size, 0.0f);
    qf4_moe_grouped_tiles_cuda(
        d, X.data(), X_q8.data(), exp_blobs.data(), blob_bytes, nullptr,
        grouped_tiles.data(), (int)grouped_tiles.size(), g_bytes, u_bytes,
        17, 17, 18, out_grouped.data(), nullptr);
    qf4_moe_grouped_tiles_cuda(
        d, X.data(), X_q8.data(), exp_blobs.data(), blob_bytes, nullptr,
        single_tiles.data(), (int)single_tiles.size(), g_bytes, u_bytes,
        17, 17, 18, out_single.data(), nullptr);

    float moe_diff = max_abs_diff(out_grouped.data(), out_single.data(), out_grouped.size());
    CHECK_TRUE(moe_diff < 1e-4f, "Grouped multi-token MoE prefill tiles mismatch vs 1-token tiles");

    std::printf("[PASS] Multi-Token 1x4/1x2/1x1 Prefill Tiling (18 types max_diff=%.2e, MoE grouped diff=%.2e)\n",
                worst_tile_err, moe_diff);
    return true;
}

static bool test_x86_igpu_opencl_coexecution() {
    namespace cm = moecher::cpu_moe;
    using namespace moecher::qwen4;
    using namespace moecher::x86_igpu;

    auto& igpu = X86IntegratedGpu::instance();

    // 1. Verify Intel-UHD-only production gating in AUTO mode:
    //    If an OpenCL GPU is non-Intel (e.g. Apple/AMD/NVIDIA test host), AUTO mode must decline it cleanly.
    if (!std::getenv("MOECHER_IGPU_ALLOW_GENERIC_CL")) {
        igpu.configure(X86IgpuMode::AUTO, -1.0f);
        (void)igpu.init();
        const auto auto_info = igpu.get_info();
        if (auto_info.active) {
            CHECK_TRUE(auto_info.vendor == X86IgpuVendor::INTEL &&
                       auto_info.profile == X86IgpuArchProfile::INTEL_UHD_XELP,
                       "AUTO mode activated on a non-Intel-UHD device");
        }
    }

    // 2. Enable OpenCL GPU kernel suite (FORCE mode allows live GPU execution on Intel UHD AND dev/CI OpenCL GPUs)
    igpu.configure(X86IgpuMode::FORCE, 1.0f);
    const bool has_cl_gpu = igpu.init();
    if (!has_cl_gpu) {
        std::printf("[SKIP] x86 iGPU OpenCL Co-Execution (no OpenCL GPU runtime on this host: %s)\n",
                    igpu.get_info().status_message.c_str());
        igpu.configure(X86IgpuMode::OFF);
        return true;
    }

    const auto info = igpu.get_info();
    std::mt19937 rng(20261215);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    const uint16_t h_d    = cm::cpu_fp32_to_fp16(0.03125f);
    const uint16_t h_dmin = cm::cpu_fp32_to_fp16(0.015625f);

    // 3. Test all 9 OpenCL compute kernels (100% iGPU offload vs pure-CPU reference across odd N=258 & M=1,7,19)
    const int32_t igpu_types[] = {0, 1, 30, 2, 8, 12, 14, 17, 18};
    const int K = 512;
    const int N = 258; // Non-multiple of 4 rows to exercise workgroup row boundary predicates
    const int M_list[] = {1, 7, 19}; // Exercises M=1 decode, M=7 odd 1x4+1x3 tail, and M=19 multi-group 1x4 tiles

    std::vector<float> X((size_t)19 * K);
    for (float& v : X) v = dist(rng);
    std::vector<uint8_t> X_q8((size_t)19 * qf4_q8_1_bytes(K));
    qf4_quantize_q8_1_cuda(X.data(), X_q8.data(), 19 * K);

    float worst_full_err = 0.0f;
    for (int32_t ty : igpu_types) {
        const size_t rb = qf4_ggml_row_bytes(ty, K);
        const size_t w_bytes = (size_t)N * rb;
        std::vector<uint8_t> h_W(w_bytes, 0);

        if (ty == 0) {
            float* wf = reinterpret_cast<float*>(h_W.data());
            for (int i = 0; i < N * K; ++i) wf[i] = dist(rng);
        } else if (ty == 1) {
            uint16_t* wh = reinterpret_cast<uint16_t*>(h_W.data());
            for (int i = 0; i < N * K; ++i) wh[i] = cm::cpu_fp32_to_fp16(dist(rng));
        } else if (ty == 30) {
            uint16_t* wb = reinterpret_cast<uint16_t*>(h_W.data());
            for (int i = 0; i < N * K; ++i) {
                float f = dist(rng);
                uint32_t u;
                std::memcpy(&u, &f, 4);
                wb[i] = (uint16_t)(u >> 16);
            }
        } else {
            for (size_t i = 0; i < w_bytes; ++i) h_W[i] = (uint8_t)(rng() & 0xFFu);
            const int n_sup = (ty == 2 || ty == 8) ? (K / 32) : (K / 256);
            const size_t blk_sz = rb / (size_t)n_sup;
            for (int r = 0; r < N; ++r) {
                for (int sb = 0; sb < n_sup; ++sb) {
                    uint8_t* blk = h_W.data() + (size_t)r * rb + (size_t)sb * blk_sz;
                    if (ty == 2 || ty == 8) {
                        std::memcpy(blk, &h_d, 2);
                    } else if (ty == 12) {
                        auto* b = reinterpret_cast<cm::block_q4_K*>(blk);
                        b->data.data.d = h_d; b->data.data.dmin = h_dmin;
                    } else if (ty == 14) {
                        reinterpret_cast<cm::block_q6_K*>(blk)->d = h_d;
                    } else if (ty == 17) {
                        auto* b = reinterpret_cast<cm::block_iq2_xs*>(blk);
                        b->d = h_d;
                        for (int q = 0; q < 32; ++q) b->qs[q] &= 0xFEFFu;
                    } else if (ty == 18) {
                        reinterpret_cast<cm::block_iq3_xxs*>(blk)->d = h_d;
                    }
                }
            }
        }

        uint8_t* d_W = nullptr;
        CHECK_TRUE(cudaMalloc(&d_W, w_bytes) == cudaSuccess && d_W != nullptr, "cudaMalloc failed for iGPU weight test");
        CHECK_TRUE((reinterpret_cast<uintptr_t>(d_W) & 4095u) == 0 || w_bytes < 65536,
                   "Large cpu_malloc weight buffer was not 4096-byte page aligned");
        std::memcpy(d_W, h_W.data(), w_bytes);

        for (int M : M_list) {
            std::vector<float> Y_cpu((size_t)M * N, 0.0f), Y_igpu((size_t)M * N, 0.0f);

            igpu.set_split_ratio(0.0f);
            qf4_project_batchM_cuda(ty, d_W, X.data(), X_q8.data(), Y_cpu.data(), M, N, K);

            const uint64_t calls_before = igpu.get_info().dispatched_calls;
            igpu.set_split_ratio(1.0f);
            qf4_project_batchM_cuda(ty, d_W, X.data(), X_q8.data(), Y_igpu.data(), M, N, K);
            const uint64_t calls_after = igpu.get_info().dispatched_calls;
            CHECK_TRUE(calls_after == calls_before + 1, "Expected live OpenCL iGPU kernel dispatch on 100% split");

            float diff = max_abs_diff(Y_cpu.data(), Y_igpu.data(), Y_cpu.size());
            worst_full_err = std::max(worst_full_err, diff);
            if (!(diff < 5e-4f)) {
                std::fprintf(stderr, "[FAIL] iGPU 100%% kernel mismatch on type=%d (%s) M=%d: diff=%.6e\n",
                             ty, qf4_ggml_type_name(ty), M, diff);
                cudaFree(d_W);
                igpu.configure(X86IgpuMode::OFF);
                return false;
            }
        }
        cudaFree(d_W);
    }

    // 4. Test 50/50 Asynchronous Hybrid CPU + iGPU Split Co-Execution above 24M MAC threshold
    //    ([M=32, N=1024, K=1024] = 33.5M MACs -> 512 rows on iGPU + 512 rows on CPU in parallel!)
    float worst_hybrid_err = 0.0f;
    {
        const int Mh = 32, Nh = 1024, Kh = 1024;
        std::vector<float> Xh((size_t)Mh * Kh);
        for (float& v : Xh) v = dist(rng);
        std::vector<uint8_t> Xh_q8((size_t)Mh * qf4_q8_1_bytes(Kh));
        qf4_quantize_q8_1_cuda(Xh.data(), Xh_q8.data(), Mh * Kh);

        const size_t rbh = qf4_ggml_row_bytes(8 /*Q8_0*/, Kh);
        const size_t wh_bytes = (size_t)Nh * rbh;
        uint8_t* d_Wh = nullptr;
        CHECK_TRUE(cudaMalloc(&d_Wh, wh_bytes) == cudaSuccess, "cudaMalloc failed for hybrid Q8_0 test");
        CHECK_TRUE((reinterpret_cast<uintptr_t>(d_Wh) & 4095u) == 0, "Expected 4096-byte page alignment on >=64KB tensor");
        for (size_t i = 0; i < wh_bytes; ++i) d_Wh[i] = (uint8_t)(rng() & 0xFFu);
        for (int r = 0; r < Nh; ++r) {
            for (int sb = 0; sb < Kh / 32; ++sb) {
                std::memcpy(d_Wh + (size_t)r * rbh + (size_t)sb * 34, &h_d, 2);
            }
        }

        std::vector<float> Y_ref((size_t)Mh * Nh, 0.0f), Y_hyb((size_t)Mh * Nh, 0.0f);
        igpu.set_split_ratio(0.0f);
        qf4_project_batchM_cuda(8, d_Wh, Xh.data(), Xh_q8.data(), Y_ref.data(), Mh, Nh, Kh);

        const auto snap0 = igpu.get_info();
        igpu.set_split_ratio(0.5f);
        qf4_project_batchM_cuda(8, d_Wh, Xh.data(), Xh_q8.data(), Y_hyb.data(), Mh, Nh, Kh);
        const auto snap1 = igpu.get_info();
        CHECK_TRUE(snap1.dispatched_calls == snap0.dispatched_calls + 1, "Hybrid 50/50 split did not dispatch to iGPU");
        CHECK_TRUE(snap1.dispatched_rows - snap0.dispatched_rows == (uint64_t)Mh * 512ULL,
                   "Hybrid 50/50 split did not partition exactly 512 rows to iGPU and 512 rows to CPU");

        worst_hybrid_err = max_abs_diff(Y_ref.data(), Y_hyb.data(), Y_ref.size());
        cudaFree(d_Wh);
        CHECK_TRUE(worst_hybrid_err < 5e-4f, "Hybrid 50/50 CPU+iGPU Q8_0 co-execution mismatch");

        // Also test cublasGemmEx BF16 (Vision ViT dense GEMM path) with 50/50 CPU+iGPU split and non-zero beta!
        cublasHandle_t h = nullptr;
        CHECK_TRUE(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS, "cublasCreate failed");
        uint16_t* d_Abf = nullptr;
        uint16_t* d_Bbf = nullptr;
        CHECK_TRUE(cudaMalloc(&d_Abf, (size_t)Nh * Kh * sizeof(uint16_t)) == cudaSuccess, "cudaMalloc A_bf16 failed");
        CHECK_TRUE(cudaMalloc(&d_Bbf, (size_t)Mh * Kh * sizeof(uint16_t)) == cudaSuccess, "cudaMalloc B_bf16 failed");
        for (size_t i = 0; i < (size_t)Nh * Kh; ++i) {
            float f = dist(rng); uint32_t u; std::memcpy(&u, &f, 4); d_Abf[i] = (uint16_t)(u >> 16);
        }
        for (size_t i = 0; i < (size_t)Mh * Kh; ++i) {
            float f = dist(rng); uint32_t u; std::memcpy(&u, &f, 4); d_Bbf[i] = (uint16_t)(u >> 16);
        }
        std::vector<float> C_ref((size_t)Nh * Mh, 1.25f), C_hyb((size_t)Nh * Mh, 1.25f);
        const float alpha = 0.75f, beta = 0.5f;

        igpu.set_split_ratio(0.0f);
        CHECK_TRUE(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, Nh, Mh, Kh, &alpha,
                                d_Abf, CUDA_R_16BF, Kh, d_Bbf, CUDA_R_16BF, Kh,
                                &beta, C_ref.data(), CUDA_R_32F, Nh,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS,
                   "cublasGemmEx pure CPU ref failed");

        igpu.set_split_ratio(0.5f);
        CHECK_TRUE(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, Nh, Mh, Kh, &alpha,
                                d_Abf, CUDA_R_16BF, Kh, d_Bbf, CUDA_R_16BF, Kh,
                                &beta, C_hyb.data(), CUDA_R_32F, Nh,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS,
                   "cublasGemmEx hybrid CPU+iGPU failed");

        float gemm_diff = max_abs_diff(C_ref.data(), C_hyb.data(), C_ref.size());
        worst_hybrid_err = std::max(worst_hybrid_err, gemm_diff);
        cudaFree(d_Abf);
        cudaFree(d_Bbf);
        cublasDestroy(h);
        CHECK_TRUE(gemm_diff < 5e-4f, "cublasGemmEx hybrid 50/50 CPU+iGPU BF16 mismatch");
    }

    const uint64_t total_dispatched = igpu.get_info().dispatched_calls;
    igpu.configure(X86IgpuMode::OFF);

    std::printf("[PASS] x86 iGPU OpenCL Co-Execution (%s, %u CUs/EUs, %llu live GPU dispatches, 9-type full max_diff=%.2e, 50/50 hybrid max_diff=%.2e)\n",
                info.device_name.c_str(),
                info.compute_units,
                (unsigned long long)total_dispatched,
                worst_full_err,
                worst_hybrid_err);
    return true;
}

int main() {
    std::printf("=== MinnieTheMoEcher Pure-CPU Backend Unit Tests ===\n");
    if (!test_runtime_and_cpuid()) return 1;
    if (!test_cublas_gemm_avx2()) return 1;
    if (!test_quantized_projections()) return 1;
    if (!test_all_k_and_iq_dots()) return 1;
    if (!test_qwen4_family_gdn_and_moe()) return 1;
    if (!test_nemotron_mamba2_and_deepseek_sinkhorn()) return 1;
    if (!test_multi_token_prefill_tiling_and_moe()) return 1;
    if (!test_x86_igpu_opencl_coexecution()) return 1;
    std::printf("=== ALL PURE-CPU UNIT TESTS PASSED ===\n");
    return 0;
}

