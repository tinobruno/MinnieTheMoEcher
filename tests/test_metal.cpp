// test_metal.cpp — Comprehensive verification suite for Metal backend on Apple Silicon
#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>
#include <random>

#include "metal/metal_backend.h"
#include "cuda/activations.cuh"
#include "cuda/qwen4_family_kernels.cuh"
#include "cuda/qwen4_kernels.cuh"

#define TEST_CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            std::cerr << "FAIL: " << msg << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
            return false; \
        } \
    } while (0)

bool test_device_and_memory() {
    std::cout << "[TEST] 1. Device detection and unified memory..." << std::endl;
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, 0);
    TEST_CHECK(err == cudaSuccess, "cudaGetDeviceProperties failed");
    std::cout << "       Device: " << prop.name << std::endl;
    std::cout << "       Total VRAM: " << (prop.totalGlobalMem / (1024 * 1024)) << " MB" << std::endl;
    std::cout << "       Compute: " << prop.major << "." << prop.minor << std::endl;
    TEST_CHECK(prop.totalGlobalMem > 0, "VRAM must be > 0");

    size_t free_mem = 0, total_mem = 0;
    cudaMemGetInfo(&free_mem, &total_mem);
    std::cout << "       Free Mem: " << (free_mem / (1024 * 1024)) << " MB / " << (total_mem / (1024 * 1024)) << " MB" << std::endl;

    // Test UMA allocation and copy
    const size_t test_size = 1024 * 1024; // 1 MB
    float* d_buf = nullptr;
    err = cudaMalloc((void**)&d_buf, test_size * sizeof(float));
    TEST_CHECK(err == cudaSuccess && d_buf != nullptr, "cudaMalloc failed");

    std::vector<float> h_in(test_size);
    for (size_t i = 0; i < test_size; i++) h_in[i] = float(i) * 0.5f;

    cudaMemcpy(d_buf, h_in.data(), test_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    std::vector<float> h_out(test_size, 0.0f);
    cudaMemcpy(h_out.data(), d_buf, test_size * sizeof(float), cudaMemcpyDeviceToHost);

    for (size_t i = 0; i < 100; i++) {
        TEST_CHECK(std::fabs(h_in[i] - h_out[i]) < 1e-5f, "Data mismatch in memory copy");
    }

    cudaFree(d_buf);
    std::cout << "       PASS: Device & Memory" << std::endl;
    return true;
}

bool test_rmsnorm() {
    std::cout << "[TEST] 2. RMSNorm Metal compute kernel..." << std::endl;
    const int dim = 4096;
    const float eps = 1e-6f;

    std::vector<__nv_bfloat16> h_x(dim);
    std::vector<__nv_bfloat16> h_w(dim);
    std::vector<float> ref_out(dim);

    float sum_sq = 0.0f;
    for (int i = 0; i < dim; i++) {
        float x_val = std::sin(float(i)) * 2.0f;
        float w_val = 1.0f + 0.1f * std::cos(float(i));
        h_x[i] = __nv_bfloat16::from_float(x_val);
        h_w[i] = __nv_bfloat16::from_float(w_val);
        sum_sq += x_val * x_val;
    }
    float rms = 1.0f / std::sqrt(sum_sq / float(dim) + eps);
    for (int i = 0; i < dim; i++) {
        ref_out[i] = h_x[i].to_float() * rms * h_w[i].to_float();
    }

    __nv_bfloat16 *d_x = nullptr, *d_w = nullptr, *d_out = nullptr;
    cudaMalloc((void**)&d_x, dim * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_w, dim * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_out, dim * sizeof(__nv_bfloat16));

    cudaMemcpy(d_x, h_x.data(), dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w.data(), dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

    rms_norm_cuda(d_out, d_x, d_w, dim, eps, 0);
    cudaDeviceSynchronize();

    std::vector<__nv_bfloat16> gpu_out(dim);
    cudaMemcpy(gpu_out.data(), d_out, dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);

    float max_err = 0.0f;
    for (int i = 0; i < dim; i++) {
        float err = std::fabs(gpu_out[i].to_float() - ref_out[i]);
        if (err > max_err) max_err = err;
    }
    std::cout << "       gpu[0]=" << gpu_out[0].to_float() << " ref[0]=" << ref_out[0] << " gpu[1]=" << gpu_out[1].to_float() << " ref[1]=" << ref_out[1] << std::endl;
    std::cout << "       Max RMSNorm error: " << max_err << std::endl;
    TEST_CHECK(max_err < 0.05f, "RMSNorm error too large");

    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_out);
    std::cout << "       PASS: RMSNorm Metal Kernel" << std::endl;
    return true;
}

bool test_softmax_argmax() {
    std::cout << "[TEST] 3. Softmax & Argmax Metal compute kernel..." << std::endl;
    const int rows = 1;
    const int cols = 8192;

    std::vector<float> h_x(cols);
    for (int i = 0; i < cols; i++) {
        h_x[i] = std::sin(float(i) * 0.1f) * 5.0f;
    }
    h_x[4321] = 50.0f; // Known peak

    float *d_x = nullptr, *d_sm = nullptr;
    int32_t *d_idx = nullptr;

    cudaMalloc((void**)&d_x, cols * sizeof(float));
    cudaMalloc((void**)&d_sm, cols * sizeof(float));
    cudaMalloc((void**)&d_idx, sizeof(int32_t));

    cudaMemcpy(d_x, h_x.data(), cols * sizeof(float), cudaMemcpyHostToDevice);

    softmax_cuda(d_sm, d_x, rows, cols, 0);
    argmax_f32_cuda(d_idx, d_sm, cols, 0);
    cudaDeviceSynchronize();

    int32_t best_idx = -1;
    float best_val = 0.0f;
    cudaMemcpy(&best_idx, d_idx, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&best_val, d_sm + 4321, sizeof(float), cudaMemcpyDeviceToHost);

    std::cout << "       Argmax detected index: " << best_idx << ", max prob: " << best_val << std::endl;
    TEST_CHECK(best_idx == 4321, "Argmax failed to find peak token");
    TEST_CHECK(best_val > 0.99f, "Peak token prob should be near 1.0");

    cudaFree(d_x);
    cudaFree(d_sm);
    cudaFree(d_idx);
    std::cout << "       PASS: Softmax & Argmax Metal Kernel" << std::endl;
    return true;
}

bool test_accelerate_gemm() {
    std::cout << "[TEST] 4. Accelerate BLAS GEMM (cublasGemmEx)..." << std::endl;
    const int M = 4, N = 8, K = 16;
    std::vector<float> h_A(M * K, 1.0f);
    std::vector<float> h_B(N * K, 1.0f); // Transposed layout for weight [N, K]
    std::vector<float> h_C(M * N, 0.0f);

    for (int i = 0; i < M * K; i++) h_A[i] = float(i % 5);
    for (int i = 0; i < N * K; i++) h_B[i] = float((i + 1) % 3);

    // CPU ref: C = A * B^T
    std::vector<float> ref_C(M * N, 0.0f);
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += h_A[m * K + k] * h_B[n * K + k];
            }
            ref_C[m * N + n] = sum;
        }
    }

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    cudaMalloc((void**)&d_A, M * K * sizeof(float));
    cudaMalloc((void**)&d_B, N * K * sizeof(float));
    cudaMalloc((void**)&d_C, M * N * sizeof(float));

    // In cuBLAS col-major: C_col(N, M) = B_col(N, K) * A_col(K, M)
    // where B is N x K (lda=K, trans=T), A is K x M (ldb=K, trans=N)
    cudaMemcpy(d_A, h_A.data(), M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), N * K * sizeof(float), cudaMemcpyHostToDevice);

    float alpha = 1.0f, beta = 0.0f;
    cublasHandle_t handle = nullptr;
    cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                 &alpha, d_B, CUDA_R_32F, K, d_A, CUDA_R_32F, K,
                 &beta, d_C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    cudaDeviceSynchronize();

    cudaMemcpy(h_C.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost);

    for (int i = 0; i < M * N; i++) {
        TEST_CHECK(std::fabs(h_C[i] - ref_C[i]) < 1e-4f, "GEMM calculation mismatch");
    }

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    std::cout << "       PASS: Accelerate BLAS GEMM" << std::endl;
    return true;
}

bool test_silu_mul() {
    std::cout << "[TEST] 5. Fused SwiGLU / silu_mul Metal compute kernel..." << std::endl;
    const int n = 2048;
    std::vector<__nv_bfloat16> h_gate(n), h_up(n), h_out(n);
    std::vector<float> ref_out(n);

    for (int i = 0; i < n; i++) {
        float g = std::sin(float(i) * 0.05f) * 3.0f;
        float u = std::cos(float(i) * 0.05f) * 2.0f;
        h_gate[i] = __nv_bfloat16::from_float(g);
        h_up[i] = __nv_bfloat16::from_float(u);

        float silu_g = g / (1.0f + std::exp(-g));
        ref_out[i] = silu_g * u;
    }

    __nv_bfloat16 *d_gate = nullptr, *d_up = nullptr, *d_out = nullptr;
    cudaMalloc((void**)&d_gate, n * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_up, n * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_out, n * sizeof(__nv_bfloat16));

    cudaMemcpy(d_gate, h_gate.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_up, h_up.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

    silu_mul_cuda(d_out, d_gate, d_up, n, 0.0f, 0);
    cudaDeviceSynchronize();

    cudaMemcpy(h_out.data(), d_out, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);

    float max_err = 0.0f;
    for (int i = 0; i < n; i++) {
        float err = std::fabs(h_out[i].to_float() - ref_out[i]);
        if (err > max_err) max_err = err;
    }
    std::cout << "       Max SwiGLU error: " << max_err << std::endl;
    TEST_CHECK(max_err < 0.05f, "SwiGLU error too large");

    cudaFree(d_gate);
    cudaFree(d_up);
    cudaFree(d_out);
    std::cout << "       PASS: SwiGLU Metal Kernel" << std::endl;
    return true;
}

bool test_rope() {
    std::cout << "[TEST] 6. RoPE Metal compute kernel..." << std::endl;
    const int n_heads = 16, head_dim = 128, rope_dim = 64, pos = 42;
    const int max_seq_len = 128;
    const int total_dim = n_heads * head_dim;

    std::vector<__nv_bfloat16> h_x(total_dim);
    for (int i = 0; i < total_dim; i++) h_x[i] = __nv_bfloat16::from_float(std::sin(float(i)));

    __nv_bfloat16 *d_x = nullptr;
    float *d_freq = nullptr;
    cudaMalloc((void**)&d_x, total_dim * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_freq, max_seq_len * rope_dim * sizeof(float));

    precompute_freqs_cuda(d_freq, max_seq_len, rope_dim, 10000.0f, 1.0f, 0, 32, 1, 0);
    cudaMemcpy(d_x, h_x.data(), total_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

    rope_cuda(d_x, n_heads, head_dim, rope_dim, pos, d_freq, false, 0);
    cudaDeviceSynchronize();

    std::vector<__nv_bfloat16> out_x(total_dim);
    cudaMemcpy(out_x.data(), d_x, total_dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);

    // Verify RoPE preserved norms across rotary dimensions
    float orig_norm = 0.0f, new_norm = 0.0f;
    for (int i = 0; i < head_dim; i++) {
        orig_norm += h_x[i].to_float() * h_x[i].to_float();
        new_norm += out_x[i].to_float() * out_x[i].to_float();
    }
    float norm_diff = std::fabs(std::sqrt(orig_norm) - std::sqrt(new_norm));
    std::cout << "       RoPE head norm preservation diff: " << norm_diff << std::endl;
    TEST_CHECK(norm_diff < 0.05f, "RoPE should preserve L2 norm of head vectors");

    cudaFree(d_x);
    cudaFree(d_freq);
    std::cout << "       PASS: RoPE Metal Kernel" << std::endl;
    return true;
}


bool test_gemv_int4_f32() {
    std::cout << "[TEST] 7. INT4 GEMV f32 (LM Head)..." << std::endl;
    const int N = 64;
    const int K = 128;
    const int num_blocks = K / 32;

    std::vector<__nv_bfloat16> h_vec(K);
    for (int i = 0; i < K; i++) h_vec[i] = __nv_bfloat16::from_float(0.1f * ((i % 5) - 2));

    std::vector<uint8_t> h_weight(N * (K / 2));
    std::vector<__nv_bfloat16> h_scale(N * num_blocks);
    for (size_t i = 0; i < h_weight.size(); i++) h_weight[i] = (uint8_t)(i & 0xFF);
    for (size_t i = 0; i < h_scale.size(); i++) h_scale[i] = __nv_bfloat16::from_float(0.05f * ((i % 3) + 1));

    std::vector<float> ref_out(N, 0.0f);
    for (int r = 0; r < N; r++) {
        float sum = 0.0f;
        for (int b = 0; b < num_blocks; b++) {
            float s = h_scale[r * num_blocks + b].to_float();
            int w_off = r * (K / 2) + b * 16;
            int a_off = b * 32;
            float b_sum = 0.0f;
            for (int i = 0; i < 16; i++) {
                uint8_t byte_val = h_weight[w_off + i];
                float q0 = float(byte_val & 0x0F) - 8.0f;
                float q1 = float(byte_val >> 4) - 8.0f;
                b_sum += q0 * h_vec[a_off + i * 2].to_float() + q1 * h_vec[a_off + i * 2 + 1].to_float();
            }
            sum += b_sum * s;
        }
        ref_out[r] = sum;
    }

    float* d_out;
    __nv_bfloat16* d_vec;
    uint8_t* d_weight;
    __nv_bfloat16* d_scale;
    cudaMalloc((void**)&d_out, N * sizeof(float));
    cudaMalloc((void**)&d_vec, K * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_weight, N * (K / 2));
    cudaMalloc((void**)&d_scale, N * num_blocks * sizeof(__nv_bfloat16));

    memcpy(d_vec, h_vec.data(), K * sizeof(__nv_bfloat16));
    memcpy(d_weight, h_weight.data(), N * (K / 2));
    memcpy(d_scale, h_scale.data(), N * num_blocks * sizeof(__nv_bfloat16));

    gemv_int4_f32_cuda(d_out, d_vec, d_weight, d_scale, N, K, 0);
    cudaDeviceSynchronize();

    float max_err = 0.0f;
    for (int r = 0; r < N; r++) {
        float err = std::fabs(d_out[r] - ref_out[r]);
        if (err > max_err) max_err = err;
    }
    std::cout << "       Max INT4 GEMV f32 (GPU) error: " << max_err << std::endl;
    cudaFree(d_out); cudaFree(d_vec); cudaFree(d_weight); cudaFree(d_scale);
    TEST_CHECK(max_err < 1e-3f, "INT4 GEMV f32 GPU error mismatch");
    std::cout << "       PASS: INT4 GEMV f32 (GPU)" << std::endl;
    return true;
}

bool test_gemv_int3_and_dequant() {
    std::cout << "[TEST] 8. INT3 GEMV & Dequantization..." << std::endl;
    const int N = 32;
    const int K = 64;
    const int num_blocks = K / 32; // 2 blocks
    const size_t bytes_per_row = (K * 3) / 8; // 24 bytes

    std::vector<__nv_bfloat16> h_vec(K);
    for (int i = 0; i < K; i++) h_vec[i] = __nv_bfloat16::from_float(0.2f * ((i % 7) - 3));

    std::vector<uint8_t> h_weight(N * bytes_per_row);
    std::vector<__nv_bfloat16> h_scale(N * num_blocks);
    for (size_t i = 0; i < h_weight.size(); i++) h_weight[i] = (uint8_t)((i * 37) & 0xFF);
    for (size_t i = 0; i < h_scale.size(); i++) h_scale[i] = __nv_bfloat16::from_float(0.1f * ((i % 4) + 1));

    // Dequantize to BF16
    std::vector<__nv_bfloat16> dequant_out(N * K);
    dequant_int3_block_cuda(dequant_out.data(), h_weight.data(), h_scale.data(), N, K, 32, 0);

    // Compute GEMV via gemv_int3_cuda
    std::vector<__nv_bfloat16> gemv_out(N);
    gemv_int3_cuda(gemv_out.data(), h_vec.data(), h_weight.data(), h_scale.data(), N, K, 0);


    // Compute expected result from dequantized weights
    float max_err = 0.0f;
    for (int r = 0; r < N; r++) {
        float sum = 0.0f;
        for (int c = 0; c < K; c++) {
            sum += dequant_out[r * K + c].to_float() * h_vec[c].to_float();
        }
        float err = std::fabs(gemv_out[r].to_float() - sum);
        if (err > max_err) max_err = err;
    }
    std::cout << "       Max INT3 GEMV vs Dequant error: " << max_err << std::endl;
    TEST_CHECK(max_err < 0.05f, "INT3 GEMV vs Dequant mismatch");
    std::cout << "       PASS: INT3 GEMV & Dequant" << std::endl;
    return true;
}

bool test_deltanet_recurrence() {
    std::cout << "[TEST] 9. DeltaNet Linear Attention recurrence (Metal GPU + rollback slots)..." << std::endl;
    const int num_k_heads = 4, num_v_heads = 12, head_dim = 128;
    const int channels = (2 * num_k_heads + num_v_heads) * head_dim; // 20 * 128 = 2560
    const int M = 3;

    __nv_bfloat16 *d_qkv = nullptr, *d_z = nullptr, *d_a = nullptr, *d_b = nullptr, *d_cw = nullptr;
    __nv_bfloat16 *d_ics = nullptr, *d_ocs = nullptr, *d_alog = nullptr, *d_dt = nullptr, *d_nw = nullptr;
    __nv_bfloat16 *d_issm = nullptr, *d_ossm = nullptr, *d_out = nullptr;
    __nv_bfloat16 *d_sconv[4] = {nullptr, nullptr, nullptr, nullptr};
    __nv_bfloat16 *d_sssm[4] = {nullptr, nullptr, nullptr, nullptr};

    cudaMalloc((void**)&d_qkv, M * channels * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_z, M * num_v_heads * head_dim * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_a, M * num_v_heads * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_b, M * num_v_heads * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_cw, channels * 4 * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_ics, channels * 4 * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_ocs, channels * 4 * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_alog, num_v_heads * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_dt, num_v_heads * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_nw, head_dim * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_issm, num_v_heads * head_dim * head_dim * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_ossm, num_v_heads * head_dim * head_dim * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_out, M * num_v_heads * head_dim * sizeof(__nv_bfloat16));

    for (int k = 0; k < 3; k++) {
        cudaMalloc((void**)&d_sconv[k], channels * 4 * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_sssm[k], num_v_heads * head_dim * head_dim * sizeof(__nv_bfloat16));
    }

    for (int i = 0; i < M * channels; i++) d_qkv[i] = __nv_bfloat16::from_float(std::sin(float(i)));
    for (int i = 0; i < M * num_v_heads * head_dim; i++) d_z[i] = __nv_bfloat16::from_float(0.5f);
    for (int i = 0; i < M * num_v_heads; i++) d_a[i] = __nv_bfloat16::from_float(-1.0f);
    for (int i = 0; i < M * num_v_heads; i++) d_b[i] = __nv_bfloat16::from_float(0.0f);
    for (int i = 0; i < channels * 4; i++) d_cw[i] = __nv_bfloat16::from_float(0.25f);
    for (int i = 0; i < channels * 4; i++) d_ics[i] = __nv_bfloat16::from_float(0.0f);
    for (int i = 0; i < num_v_heads; i++) d_alog[i] = __nv_bfloat16::from_float(-0.5f);
    for (int i = 0; i < num_v_heads; i++) d_dt[i] = __nv_bfloat16::from_float(0.1f);
    for (int i = 0; i < head_dim; i++) d_nw[i] = __nv_bfloat16::from_float(1.0f);
    for (int i = 0; i < num_v_heads * head_dim * head_dim; i++) d_issm[i] = __nv_bfloat16::from_float(0.0f);

    deltanet_linear_attention_decode_batch_cuda(
        d_out, d_qkv, d_z, d_a, d_b,
        d_cw, d_ics, d_ocs,
        d_sconv[0], d_sconv[1], d_sconv[2], nullptr,
        d_alog, d_dt, d_nw,
        d_issm, d_ossm,
        d_sssm[0], d_sssm[1], d_sssm[2], nullptr,
        num_k_heads, num_v_heads, head_dim, M, 0);
    cudaStreamSynchronize(0);

    // Verify GPU output and reasonable bounded values
    float norm_sum = 0.0f;
    for (int i = 0; i < M * num_v_heads * head_dim; i++) {
        float v = d_out[i].to_float();
        TEST_CHECK(!std::isnan(v) && !std::isinf(v), "DeltaNet output is NaN or Inf");
        norm_sum += v * v;
    }
    std::cout << "       DeltaNet GPU output energy norm: " << std::sqrt(norm_sum) << std::endl;
    TEST_CHECK(norm_sum > 0.01f, "DeltaNet GPU output is unexpectedly zero");

    // Verify rollback slots were written
    float sconv0_norm = 0.0f, sssm0_norm = 0.0f;
    for (int i = 0; i < channels * 4; i++) {
        float v = d_sconv[0][i].to_float();
        sconv0_norm += v * v;
    }
    for (int i = 0; i < num_v_heads * head_dim * head_dim; i++) {
        float v = d_sssm[0][i].to_float();
        sssm0_norm += v * v;
    }
    std::cout << "       DeltaNet slot_conv_0 energy norm: " << std::sqrt(sconv0_norm) << std::endl;
    std::cout << "       DeltaNet slot_ssm_0 energy norm: " << std::sqrt(sssm0_norm) << std::endl;
    TEST_CHECK(sconv0_norm > 0.01f, "DeltaNet slot_conv_0 is unexpectedly zero");
    TEST_CHECK(sssm0_norm > 0.01f, "DeltaNet slot_ssm_0 is unexpectedly zero");

    cudaFree(d_qkv); cudaFree(d_z); cudaFree(d_a); cudaFree(d_b); cudaFree(d_cw);
    cudaFree(d_ics); cudaFree(d_ocs); cudaFree(d_alog); cudaFree(d_dt); cudaFree(d_nw);
    cudaFree(d_issm); cudaFree(d_ossm); cudaFree(d_out);
    for (int k = 0; k < 3; k++) {
        cudaFree(d_sconv[k]);
        cudaFree(d_sssm[k]);
    }

    std::cout << "       PASS: DeltaNet Recurrence & Rollback Slots on Metal GPU" << std::endl;
    return true;
}


bool test_gemv_int4_gpu() {
    std::cout << "[TEST] 10. INT4 GEMV Metal GPU kernel (gemv_int4_cuda)..." << std::endl;
    const int N = 64;
    const int K = 128;
    const int num_blocks = K / 32;

    std::vector<__nv_bfloat16> h_vec(K);
    for (int i = 0; i < K; i++) h_vec[i] = __nv_bfloat16::from_float(0.1f * ((i % 5) - 2));

    std::vector<uint8_t> h_weight(N * (K / 2));
    std::vector<__nv_bfloat16> h_scale(N * num_blocks);
    for (size_t i = 0; i < h_weight.size(); i++) h_weight[i] = (uint8_t)(i & 0xFF);
    for (size_t i = 0; i < h_scale.size(); i++) h_scale[i] = __nv_bfloat16::from_float(0.05f * ((i % 3) + 1));

    std::vector<float> ref_out(N, 0.0f);
    for (int r = 0; r < N; r++) {
        float sum = 0.0f;
        for (int b = 0; b < num_blocks; b++) {
            float sc = h_scale[r * num_blocks + b].to_float();
            int w_off = r * (K / 2) + b * 16;
            int a_off = b * 32;
            float b_sum = 0.0f;
            for (int i = 0; i < 16; i++) {
                uint8_t byte_val = h_weight[w_off + i];
                float q0 = float(byte_val & 0x0F) - 8.0f;
                float q1 = float(byte_val >> 4) - 8.0f;
                b_sum += q0 * h_vec[a_off + i * 2].to_float() + q1 * h_vec[a_off + i * 2 + 1].to_float();
            }
            sum += b_sum * sc;
        }
        ref_out[r] = sum;
    }

    __nv_bfloat16 *d_out, *d_vec, *d_scale;
    uint8_t *d_weight;
    cudaMalloc((void**)&d_out, N * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_vec, K * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_weight, N * (K / 2));
    cudaMalloc((void**)&d_scale, N * num_blocks * sizeof(__nv_bfloat16));

    memcpy(d_vec, h_vec.data(), K * sizeof(__nv_bfloat16));
    memcpy(d_weight, h_weight.data(), N * (K / 2));
    memcpy(d_scale, h_scale.data(), N * num_blocks * sizeof(__nv_bfloat16));

    gemv_int4_cuda(d_out, d_vec, d_weight, d_scale, N, K, 0);
    cudaDeviceSynchronize();

    float max_err = 0.0f;
    for (int r = 0; r < N; r++) {
        float gpu_val = d_out[r].to_float();
        float err = std::fabs(gpu_val - ref_out[r]);
        if (err > max_err) max_err = err;
    }
    std::cout << "       Max INT4 GPU kernel error: " << max_err << std::endl;
    TEST_CHECK(max_err < 0.1f, "INT4 GPU kernel mismatch");
    std::cout << "       PASS: INT4 GEMV Metal GPU kernel" << std::endl;

    // Now test residual version
    gemv_int4_residual_cuda(d_out, d_vec, d_weight, d_scale, N, K, 0);
    cudaDeviceSynchronize();
    float max_res_err = 0.0f;
    for (int r = 0; r < N; r++) {
        float gpu_val = d_out[r].to_float();
        float err = std::fabs(gpu_val - 2.0f * ref_out[r]);
        if (err > max_res_err) max_res_err = err;
    }
    std::cout << "       Max INT4 GPU residual error: " << max_res_err << std::endl;
    TEST_CHECK(max_res_err < 0.2f, "INT4 GPU residual mismatch");
    std::cout << "       PASS: INT4 GEMV Metal GPU residual kernel" << std::endl;

    cudaFree(d_out); cudaFree(d_vec); cudaFree(d_weight); cudaFree(d_scale);
    return true;
}


bool test_gemv_int3_gpu() {
    std::cout << "[TEST] 11. INT3 GEMV Metal GPU kernel (gemv_int3_cuda)..." << std::endl;
    const int N = 32;
    const int K = 64;
    const int num_blocks = K / 32;
    const size_t bytes_per_row = (K * 3) / 8;

    std::vector<__nv_bfloat16> h_vec(K);
    for (int i = 0; i < K; i++) h_vec[i] = __nv_bfloat16::from_float(0.2f * ((i % 7) - 3));

    std::vector<uint8_t> h_weight(N * bytes_per_row);
    std::vector<__nv_bfloat16> h_scale(N * num_blocks);
    for (size_t i = 0; i < h_weight.size(); i++) h_weight[i] = (uint8_t)((i * 37) & 0xFF);
    for (size_t i = 0; i < h_scale.size(); i++) h_scale[i] = __nv_bfloat16::from_float(0.1f * ((i % 4) + 1));

    std::vector<float> ref_out(N, 0.0f);
    for (int r = 0; r < N; r++) {
        float sum = 0.0f;
        for (int b = 0; b < num_blocks; b++) {
            float s = h_scale[r * num_blocks + b].to_float();
            const uint8_t* blk_w = h_weight.data() + r * bytes_per_row + b * 12;
            int in_idx = b * 32;
            for (int i = 0; i < 4; i++) {
                uint8_t b0 = blk_w[i * 3 + 0], b1 = blk_w[i * 3 + 1], b2 = blk_w[i * 3 + 2];
                float w0 = ((float)(b0 & 0x07) - 4.0f) * s;
                float w1 = ((float)((b0 >> 3) & 0x07) - 4.0f) * s;
                float w2 = ((float)((b0 >> 6) | ((b1 & 0x01) << 2)) - 4.0f) * s;
                float w3 = ((float)((b1 >> 1) & 0x07) - 4.0f) * s;
                float w4 = ((float)((b1 >> 4) & 0x07) - 4.0f) * s;
                float w5 = ((float)((b1 >> 7) | ((b2 & 0x03) << 1)) - 4.0f) * s;
                float w6 = ((float)((b2 >> 2) & 0x07) - 4.0f) * s;
                float w7 = ((float)((b2 >> 5) & 0x07) - 4.0f) * s;
                sum += w0 * h_vec[in_idx + i * 8 + 0].to_float() +
                       w1 * h_vec[in_idx + i * 8 + 1].to_float() +
                       w2 * h_vec[in_idx + i * 8 + 2].to_float() +
                       w3 * h_vec[in_idx + i * 8 + 3].to_float() +
                       w4 * h_vec[in_idx + i * 8 + 4].to_float() +
                       w5 * h_vec[in_idx + i * 8 + 5].to_float() +
                       w6 * h_vec[in_idx + i * 8 + 6].to_float() +
                       w7 * h_vec[in_idx + i * 8 + 7].to_float();
            }
        }
        ref_out[r] = sum;
    }

    __nv_bfloat16 *d_out, *d_vec, *d_scale;
    uint8_t *d_weight;
    cudaMalloc((void**)&d_out, N * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_vec, K * sizeof(__nv_bfloat16));
    cudaMalloc((void**)&d_weight, N * bytes_per_row);
    cudaMalloc((void**)&d_scale, N * num_blocks * sizeof(__nv_bfloat16));

    memcpy(d_vec, h_vec.data(), K * sizeof(__nv_bfloat16));
    memcpy(d_weight, h_weight.data(), N * bytes_per_row);
    memcpy(d_scale, h_scale.data(), N * num_blocks * sizeof(__nv_bfloat16));

    gemv_int3_cuda(d_out, d_vec, d_weight, d_scale, N, K, 0);
    cudaDeviceSynchronize();

    float max_err = 0.0f;
    for (int r = 0; r < N; r++) {
        float gpu_val = d_out[r].to_float();
        float err = std::fabs(gpu_val - ref_out[r]);
        if (err > max_err) max_err = err;
    }
    std::cout << "       Max INT3 GPU kernel error: " << max_err << std::endl;
    TEST_CHECK(max_err < 0.05f, "INT3 GPU kernel mismatch");
    std::cout << "       PASS: INT3 GEMV Metal GPU kernel" << std::endl;

    gemv_int3_residual_cuda(d_out, d_vec, d_weight, d_scale, N, K, 0);
    cudaDeviceSynchronize();

    float max_res_err = 0.0f;
    for (int r = 0; r < N; r++) {
        float gpu_val = d_out[r].to_float();
        float err = std::fabs(gpu_val - 2.0f * ref_out[r]);
        if (err > max_res_err) max_res_err = err;
    }
    std::cout << "       Max INT3 GPU residual error: " << max_res_err << std::endl;
    TEST_CHECK(max_res_err < 0.1f, "INT3 GPU residual mismatch");
    std::cout << "       PASS: INT3 GEMV Metal GPU residual kernel" << std::endl;

    cudaFree(d_out); cudaFree(d_vec); cudaFree(d_weight); cudaFree(d_scale);
    return true;
}


bool test_gqa_attention() {
    std::cout << "[TEST] 12. GQA Attention Metal compute kernel..." << std::endl;
    int n_q_heads = 24, n_kv_heads = 4, head_dim = 256, max_seq = 64;
    size_t q_bytes = 2 * n_q_heads * head_dim * sizeof(__nv_bfloat16);
    size_t kv_bytes = n_kv_heads * head_dim * sizeof(__nv_bfloat16);
    size_t out_bytes = n_q_heads * head_dim * sizeof(__nv_bfloat16);
    size_t cache_bytes = max_seq * n_kv_heads * head_dim;

    __nv_bfloat16* qg = (__nv_bfloat16*)nullptr; cudaMalloc((void**)&qg, q_bytes);
    __nv_bfloat16* k = (__nv_bfloat16*)nullptr; cudaMalloc((void**)&k, kv_bytes);
    __nv_bfloat16* v = (__nv_bfloat16*)nullptr; cudaMalloc((void**)&v, kv_bytes);
    __nv_bfloat16* qn = (__nv_bfloat16*)nullptr; cudaMalloc((void**)&qn, head_dim * sizeof(__nv_bfloat16));
    __nv_bfloat16* kn = (__nv_bfloat16*)nullptr; cudaMalloc((void**)&kn, head_dim * sizeof(__nv_bfloat16));
    uint8_t* k_cache = (uint8_t*)nullptr; cudaMalloc((void**)&k_cache, cache_bytes);
    uint8_t* v_cache = (uint8_t*)nullptr; cudaMalloc((void**)&v_cache, cache_bytes);
    __nv_bfloat16* out = (__nv_bfloat16*)nullptr; cudaMalloc((void**)&out, out_bytes);

    for (size_t i = 0; i < 2 * n_q_heads * head_dim; i++) qg[i] = __nv_bfloat16::from_float(0.01f * (i % 10));
    for (size_t i = 0; i < n_kv_heads * head_dim; i++) {
        k[i] = __nv_bfloat16::from_float(0.02f * (i % 7));
        v[i] = __nv_bfloat16::from_float(0.03f * (i % 5));
    }
    for (int i = 0; i < head_dim; i++) {
        qn[i] = __nv_bfloat16::from_float(0.0f);
        kn[i] = __nv_bfloat16::from_float(0.0f);
    }
    cudaMemset(k_cache, 0, cache_bytes);
    cudaMemset(v_cache, 0, cache_bytes);
    cudaMemset(out, 0, out_bytes);

    qwen_gqa_decode_gated_fp8_batch_cuda(
        out, qg, k, v, qn, kn, k_cache, v_cache,
        n_q_heads, n_kv_heads, head_dim, nullptr, 0, 1, max_seq, 10000.0f, 1e-6f, nullptr);
    metal_stream_synchronize(nullptr);

    float norm = 0.0f;
    for (size_t i = 0; i < n_q_heads * head_dim; i++) {
        float val = out[i].to_float();
        TEST_CHECK(!std::isnan(val) && !std::isinf(val), "GQA output is NaN or Inf");
        norm += val * val;
    }
    std::cout << "       GQA Attention output norm: " << std::sqrt(norm) << std::endl;
    TEST_CHECK(norm > 0.001f, "GQA output norm unexpectedly zero");
    std::cout << "       PASS: GQA Attention Metal Kernel" << std::endl;
    cudaFree(qg); cudaFree(k); cudaFree(v); cudaFree(qn); cudaFree(kn); cudaFree(k_cache); cudaFree(v_cache); cudaFree(out);
    return true;
}

bool test_qf4_kernels() {
    std::cout << "[TEST] 13. Qwen4 Family (qf4_*) Native Metal Kernels..." << std::endl;
    using namespace moecher::qwen4;

    // 13a. Verify Q8_1 quantization + quantized MMVQ vs dequantized BF16 GEMM across Q8_0, IQ4_NL, IQ3_XXS, IQ2_XS, Q4_K
    const int K = 256, N = 32, M = 3;
    float* d_x = nullptr;       cudaMalloc((void**)&d_x, M * K * sizeof(float));
    void*  d_xq8 = nullptr;     cudaMalloc(&d_xq8, M * qf4_q8_1_bytes(K));
    uint16_t* d_wbf = nullptr;  cudaMalloc((void**)&d_wbf, N * K * sizeof(uint16_t));
    float* d_yq = nullptr;      cudaMalloc((void**)&d_yq, M * N * sizeof(float));
    float* d_yref = nullptr;    cudaMalloc((void**)&d_yref, M * N * sizeof(float));

    for (int i = 0; i < M * K; ++i) d_x[i] = 0.25f * std::sin(0.13f * float(i + 1));
    qf4_quantize_q8_1_cuda(d_x, d_xq8, M * K, 0);

    const int32_t test_types[] = {8 /*Q8_0*/, 20 /*IQ4_NL*/, 18 /*IQ3_XXS*/, 17 /*IQ2_XS*/, 12 /*Q4_K*/};
    for (int32_t qt : test_types) {
        size_t rb = qf4_ggml_row_bytes(qt, K);
        uint8_t* d_wq = nullptr;
        cudaMalloc((void**)&d_wq, N * rb);
        // Populate deterministic valid block bytes (moderate fp16 scale 0x3000 = 0.125 in half, pseudo-random payload)
        for (int r = 0; r < N; ++r) {
            uint8_t* row = d_wq + r * rb;
            for (size_t b = 0; b < rb; ++b) row[b] = uint8_t((r * 131 + b * 17 + 7) & 0x7F);
            // Put clean fp16 scale headers (0x3000 = 0.125, dmin = 0x2800 = 0.03125)
            int blk_sz = (qt == 8) ? 34 : (qt == 20 ? 18 : (qt == 18 ? 98 : (qt == 17 ? 74 : 144)));
            for (size_t off = 0; off < rb; off += blk_sz) {
                uint16_t* h = (uint16_t*)(row + off);
                h[0] = 0x3000;
                if (qt == 12) h[1] = 0x2800;
            }
        }
        qf4_dequant_to_bf16_cuda(qt, d_wq, d_wbf, N, K, 0);
        qf4_project_batchM_cuda(30 /*BF16*/, d_wbf, d_x, nullptr, d_yref, M, N, K, 0);
        qf4_project_batchM_cuda(qt, d_wq, d_x, d_xq8, d_yq, M, N, K, 0);
        cudaDeviceSynchronize();

        float max_diff = 0.0f, max_mag = 0.0f;
        for (int i = 0; i < M * N; ++i) {
            TEST_CHECK(std::isfinite(d_yq[i]) && std::isfinite(d_yref[i]), "Non-finite qf4_project output");
            max_mag = std::max(max_mag, std::fabs(d_yref[i]));
        }
        for (int i = 0; i < M * N; ++i) {
            max_diff = std::max(max_diff, std::fabs(d_yq[i] - d_yref[i]));
        }
        float norm_err = max_diff / std::max(1.0f, max_mag);
        std::cout << "       type=" << qf4_ggml_type_name(qt)
                  << " yq[0]=" << d_yq[0] << " yref[0]=" << d_yref[0]
                  << " max_mag=" << max_mag << " max_diff=" << max_diff << " norm_err=" << norm_err << std::endl;
        TEST_CHECK(norm_err < 0.02f, "qf4_project_batchM mismatch against dequantized BF16 reference");
        cudaFree(d_wq);
    }

    // 13b. Verify Tier-2 GPU pointer table (`d_vram_exp_table` across separate MTLBuffers) vs contiguous `base_vram_exp`
    Qf4Dims d{};
    d.hidden_size = 256; d.hc_count = 4; d.hc_lowrank = 32;
    d.gdn_k_heads = 2; d.gdn_v_heads = 4; d.gdn_head_dim = 128;
    d.qsa_q_heads = 4; d.qsa_kv_heads = 2; d.qsa_head_dim = 256;
    d.n_experts = 8; d.top_k = 4; d.moe_inter = 64; d.shared_inter = 64;

    const int32_t exp_t = 18 /*IQ3_XXS*/;
    const size_t ge_b = d.moe_inter * qf4_ggml_row_bytes(exp_t, d.hidden_size);
    const size_t ue_b = ge_b;
    const size_t de_b = d.hidden_size * qf4_ggml_row_bytes(8 /*Q8_0*/, d.moe_inter);
    const size_t blob_b = ge_b + ue_b + de_b;

    uint8_t* d_contig_exp = nullptr; cudaMalloc((void**)&d_contig_exp, d.n_experts * blob_b);
    uint8_t* d_sep_exp[8] = {nullptr};
    const uint8_t** d_exp_table = nullptr; cudaMalloc((void**)&d_exp_table, d.n_experts * sizeof(uint8_t*));
    for (int e = 0; e < d.n_experts; ++e) {
        cudaMalloc((void**)&d_sep_exp[e], blob_b);
        uint8_t* dst_c = d_contig_exp + e * blob_b;
        for (size_t b = 0; b < blob_b; ++b) dst_c[b] = uint8_t((e * 53 + b * 11) & 0x3F);
        // Set clean fp16 scales on gate, up, down blocks
        for (size_t off = 0; off < ge_b + ue_b; off += 98) *(uint16_t*)(dst_c + off) = 0x2C00;
        for (size_t off = ge_b + ue_b; off < blob_b; off += 34) *(uint16_t*)(dst_c + off) = 0x2C00;
        std::memcpy(d_sep_exp[e], dst_c, blob_b);
        d_exp_table[e] = d_sep_exp[e];
    }

    uint16_t *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_d = nullptr;
    cudaMalloc((void**)&d_sh_g, d.shared_inter * d.hidden_size * 2);
    cudaMalloc((void**)&d_sh_u, d.shared_inter * d.hidden_size * 2);
    cudaMalloc((void**)&d_sh_d, d.hidden_size * d.shared_inter * 2);
    for (int i = 0; i < d.shared_inter * d.hidden_size; ++i) {
        d_sh_g[i] = __nv_bfloat16::from_float(0.02f * std::cos(float(i))).__x;
        d_sh_u[i] = __nv_bfloat16::from_float(0.02f * std::sin(float(i))).__x;
        d_sh_d[i] = __nv_bfloat16::from_float(0.02f * std::cos(0.5f * float(i))).__x;
    }

    int32_t* d_top_idx = nullptr; cudaMalloc((void**)&d_top_idx, 16 * d.top_k * sizeof(int32_t));
    float*   d_top_w   = nullptr; cudaMalloc((void**)&d_top_w,   16 * d.top_k * sizeof(float));
    d_top_idx[0] = 5; d_top_idx[1] = 1; d_top_idx[2] = 7; d_top_idx[3] = 2;
    d_top_w[0] = 0.4f; d_top_w[1] = 0.3f; d_top_w[2] = 0.2f; d_top_w[3] = 0.1f;

    float *d_down_contig = nullptr, *d_down_table = nullptr;
    void*  d_q8_interm   = nullptr;
    cudaMalloc((void**)&d_down_contig, (d.top_k + 1) * d.hidden_size * sizeof(float));
    cudaMalloc((void**)&d_down_table,  (d.top_k + 1) * d.hidden_size * sizeof(float));
    cudaMalloc(&d_q8_interm, 64 * 1024);

    qf4_moe_shexp_and_l1_decode_cuda(
        d, d_x, d_xq8,
        d_sh_g, 30, d_sh_u, 30, d_sh_d, 30,
        d_contig_exp, nullptr, ge_b, ue_b, blob_b,
        exp_t, exp_t, 8 /*Q8_0*/, d_top_idx, d_down_contig, d_q8_interm, 0);

    qf4_moe_shexp_and_l1_decode_cuda(
        d, d_x, d_xq8,
        d_sh_g, 30, d_sh_u, 30, d_sh_d, 30,
        nullptr, d_exp_table, ge_b, ue_b, blob_b,
        exp_t, exp_t, 8 /*Q8_0*/, d_top_idx, d_down_table, d_q8_interm, 0);
    cudaDeviceSynchronize();

    float table_diff = 0.0f, energy = 0.0f;
    for (int i = 0; i < (d.top_k + 1) * d.hidden_size; ++i) {
        table_diff = std::max(table_diff, std::fabs(d_down_contig[i] - d_down_table[i]));
        energy += d_down_table[i] * d_down_table[i];
    }
    std::cout << "       MoE Tier-2 GPU PtrTable vs Contig diff=" << table_diff << " energy=" << energy << std::endl;
    TEST_CHECK(table_diff == 0.0f && energy > 1e-6f, "MoE pointer-table vs contiguous mismatch");

    // 13c. Verify Masked Argmax BatchM
    const int V = 1000;
    float* d_logits = nullptr;  cudaMalloc((void**)&d_logits, 2 * V * sizeof(float));
    float* d_arg_sc = nullptr;  cudaMalloc((void**)&d_arg_sc, 2 * 256 * sizeof(float));
    int32_t* d_ids  = nullptr;  cudaMalloc((void**)&d_ids, 2 * sizeof(int32_t));
    for (int i = 0; i < 2 * V; ++i) d_logits[i] = float(i % V) * 0.01f;
    d_logits[777] = 100.0f;     // masked out!
    d_logits[456] = 50.0f;      // expected winner row 0
    d_logits[V + 888] = 90.0f;  // expected winner row 1
    qf4_masked_argmax_batchM_cuda(d_logits, V, 2, 777, -1, -1, -1, -1, d_arg_sc, d_ids, 0);
    cudaDeviceSynchronize();
    TEST_CHECK(d_ids[0] == 456 && d_ids[1] == 888, "qf4_masked_argmax_batchM failed");

    // 13d. Verify Apple M6 Hardware MPP Prefill (M = 37, N = 96, K = 256) vs M = 1 Decode & Specialized IQ3_XXS MoE Tiles
    {
        const int Mp = 37, Np = 96, Kp = 256;
        float *dxp = nullptr, *dyp_mpp = nullptr, *dyp_m1 = nullptr;
        void  *dxp_q8 = nullptr, *dws = nullptr;
        uint16_t *dw_bf = nullptr;
        cudaMalloc((void**)&dxp, Mp * Kp * sizeof(float));
        cudaMalloc(&dxp_q8, Mp * qf4_q8_1_bytes(Kp));
        cudaMalloc((void**)&dw_bf, Np * Kp * sizeof(uint16_t));
        cudaMalloc((void**)&dyp_mpp, Mp * Np * sizeof(float));
        cudaMalloc((void**)&dyp_m1,  Mp * Np * sizeof(float));
        cudaMalloc(&dws, 2 * 1024 * 1024);
        qf4_bind_workspace_cuda(0, nullptr, dws, 2 * 1024 * 1024);

        for (int i = 0; i < Mp * Kp; ++i) dxp[i] = 0.2f * std::cos(0.07f * float(i + 3));
        qf4_quantize_q8_1_cuda(dxp, dxp_q8, Mp * Kp, 0);

        for (int32_t qt : {30 /*BF16*/, 8 /*Q8_0*/, 18 /*IQ3_XXS*/, 12 /*Q4_K*/}) {
            size_t rb = qf4_ggml_row_bytes(qt, Kp);
            uint8_t* dwq = nullptr;
            cudaMalloc((void**)&dwq, Np * rb);
            if (qt == 30) {
                for (int i = 0; i < Np * Kp; ++i) ((uint16_t*)dwq)[i] = __nv_bfloat16::from_float(0.05f * std::sin(0.11f * float(i))).__x;
            } else {
                int blk_sz = (qt == 8) ? 34 : (qt == 18 ? 98 : 144);
                for (int r = 0; r < Np; ++r) {
                    uint8_t* row = dwq + r * rb;
                    for (size_t b = 0; b < rb; ++b) row[b] = uint8_t((r * 97 + b * 23 + 5) & 0x7F);
                    for (size_t off = 0; off < rb; off += blk_sz) {
                        uint16_t* h = (uint16_t*)(row + off);
                        h[0] = 0x2E00;
                        if (qt == 12) h[1] = 0x2600;
                    }
                }
            }
            // M = 37 MPP batched path
            qf4_project_batchM_cuda(qt, dwq, dxp, dxp_q8, dyp_mpp, Mp, Np, Kp, 0);
            // M = 1 sequential reference
            const size_t q8_stride = qf4_q8_1_bytes(Kp);
            for (int m = 0; m < Mp; ++m) {
                qf4_project_batchM_cuda(qt, dwq, dxp + m * Kp, (const uint8_t*)dxp_q8 + m * q8_stride, dyp_m1 + m * Np, 1, Np, Kp, 0);
            }
            cudaDeviceSynchronize();

            float max_d = 0.0f, max_m = 0.0f;
            for (int i = 0; i < Mp * Np; ++i) {
                max_m = std::max(max_m, std::fabs(dyp_m1[i]));
                max_d = std::max(max_d, std::fabs(dyp_mpp[i] - dyp_m1[i]));
            }
            float rel = max_d / std::max(1.0f, max_m);
            std::cout << "       MPP M=37 type=" << qf4_ggml_type_name(qt) << " max_diff=" << max_d << " rel_err=" << rel << std::endl;
            TEST_CHECK(rel < 0.025f, "MPP M=37 vs M=1 mismatch");
            cudaFree(dwq);
        }

        // Verify Specialized (IQ3_XXS, Q8_0) M=1 Decode vs Multi-Token Grouped Tiles (d.moe_inter = 256)
        Qf4Dims dm{};
        dm.hidden_size = 256; dm.hc_count = 4; dm.hc_lowrank = 32;
        dm.n_experts = 4; dm.top_k = 2; dm.moe_inter = 256; dm.shared_inter = 256;
        const size_t ge2 = dm.moe_inter * qf4_ggml_row_bytes(18, dm.hidden_size);
        const size_t de2 = dm.hidden_size * qf4_ggml_row_bytes(18, dm.moe_inter);
        const size_t blob2 = ge2 * 2 + de2;
        uint8_t* dexp2 = nullptr; cudaMalloc((void**)&dexp2, dm.n_experts * blob2);
        for (int e = 0; e < dm.n_experts; ++e) {
            uint8_t* p = dexp2 + e * blob2;
            for (size_t b = 0; b < blob2; ++b) p[b] = uint8_t((e * 41 + b * 13) & 0x3F);
            for (size_t off = 0; off < blob2; off += 98) *(uint16_t*)(p + off) = 0x2C00;
        }
        size_t sh_gu_b = dm.shared_inter * qf4_ggml_row_bytes(8, dm.hidden_size);
        size_t sh_dn_b = dm.hidden_size * qf4_ggml_row_bytes(8, dm.shared_inter);
        uint8_t *dshg = nullptr, *dshu = nullptr, *dshd = nullptr;
        cudaMalloc((void**)&dshg, sh_gu_b); cudaMalloc((void**)&dshu, sh_gu_b); cudaMalloc((void**)&dshd, sh_dn_b);
        for (size_t b = 0; b < sh_gu_b; ++b) { dshg[b] = uint8_t((b * 7) & 0x1F); dshu[b] = uint8_t((b * 11) & 0x1F); }
        for (size_t b = 0; b < sh_dn_b; ++b) { dshd[b] = uint8_t((b * 17) & 0x1F); }
        for (size_t off = 0; off < sh_gu_b; off += 34) { *(uint16_t*)(dshg + off) = 0x2A00; *(uint16_t*)(dshu + off) = 0x2A00; }
        for (size_t off = 0; off < sh_dn_b; off += 34) { *(uint16_t*)(dshd + off) = 0x2A00; }

        int32_t* dti2 = nullptr; cudaMalloc((void**)&dti2, 3 * dm.top_k * sizeof(int32_t));
        float*   dtw2 = nullptr; cudaMalloc((void**)&dtw2, 3 * dm.top_k * sizeof(float));
        // 3 tokens sharing experts 1 and 2 so tiles have cnt = 3!
        for (int m = 0; m < 3; ++m) {
            dti2[m * 2 + 0] = 1; dti2[m * 2 + 1] = 2;
            dtw2[m * 2 + 0] = 0.6f; dtw2[m * 2 + 1] = 0.4f;
        }
        float *d_R_m1 = nullptr, *d_R_tile = nullptr, *d_gates2 = nullptr, *d_sh_gate2 = nullptr, *d_sub2 = nullptr, *d_scr2 = nullptr, *d_dn2 = nullptr;
        void *d_q8i2 = nullptr;
        Qf4MoETileTask* d_tt2 = nullptr;
        int32_t* d_nt2 = nullptr;
        cudaMalloc((void**)&d_R_m1, 3 * dm.hc_total() * sizeof(float));
        cudaMalloc((void**)&d_R_tile, 3 * dm.hc_total() * sizeof(float));
        cudaMalloc((void**)&d_gates2, 3 * dm.hc_count * sizeof(float));
        cudaMalloc((void**)&d_sh_gate2, 3 * sizeof(float));
        cudaMalloc((void**)&d_sub2, 3 * dm.hidden_size * sizeof(float));
        cudaMalloc((void**)&d_scr2, 64 * 1024 * sizeof(float));
        cudaMalloc((void**)&d_dn2, (dm.top_k + 1) * dm.hidden_size * sizeof(float));
        cudaMalloc(&d_q8i2, 512 * 1024);
        cudaMalloc((void**)&d_tt2, 16 * sizeof(Qf4MoETileTask));
        cudaMalloc((void**)&d_nt2, sizeof(int32_t));
        cudaMemset(d_R_m1, 0, 3 * dm.hc_total() * sizeof(float));
        cudaMemset(d_R_tile, 0, 3 * dm.hc_total() * sizeof(float));
        for (int i = 0; i < 3 * dm.hc_count; ++i) d_gates2[i] = 0.5f;
        for (int i = 0; i < 3; ++i) d_sh_gate2[i] = 0.7f;

        for (int m = 0; m < 3; ++m) {
            qf4_moe_shexp_and_l1_decode_cuda(
                dm, dxp + m * Kp, (const uint8_t*)dxp_q8 + m * qf4_q8_1_bytes(Kp),
                dshg, 8, dshu, 8, dshd, 8, dexp2, nullptr, ge2, ge2, blob2,
                18, 18, 18, dti2 + m * 2, d_dn2, d_q8i2, 0);
            qf4_moe_accum_hc_write_decode_cuda(
                dm, d_R_m1 + m * dm.hc_total(), d_dn2, dtw2 + m * 2, d_sh_gate2 + m, d_gates2 + m * dm.hc_count, nullptr, 0);
        }
        qf4_moe_all_vram_smallM_cuda(
            dm, d_R_tile, dxp, dxp_q8, d_gates2,
            dshg, 8, dshu, 8, dshd, 8, d_sh_gate2,
            dexp2, nullptr, ge2, ge2, blob2, 18, 18, 18,
            dti2, dtw2, 3, d_tt2, d_nt2, d_sub2, d_scr2, d_q8i2, 0);
        cudaDeviceSynchronize();

        float max_moe_d = 0.0f, max_moe_m = 0.0f;
        for (int i = 0; i < 3 * dm.hc_total(); ++i) {
            max_moe_m = std::max(max_moe_m, std::fabs(d_R_m1[i]));
            max_moe_d = std::max(max_moe_d, std::fabs(d_R_m1[i] - d_R_tile[i]));
        }
        std::cout << "       Specialized IQ3_XXS+Q8_0 Decode vs Multi-Token Tile diff=" << max_moe_d << " max_mag=" << max_moe_m << std::endl;
        TEST_CHECK(max_moe_m > 1e-4f && (max_moe_d / std::max(1.0f, max_moe_m)) < 1e-4f, "Specialized IQ3_XXS Decode vs Tile mismatch");

        qf4_bind_workspace_cuda(0, nullptr, nullptr, 0);
        cudaFree(dexp2); cudaFree(dshg); cudaFree(dshu); cudaFree(dshd);
        cudaFree(dti2); cudaFree(dtw2); cudaFree(d_R_m1); cudaFree(d_R_tile);
        cudaFree(d_gates2); cudaFree(d_sh_gate2); cudaFree(d_sub2); cudaFree(d_scr2);
        cudaFree(d_dn2); cudaFree(d_q8i2); cudaFree(d_tt2); cudaFree(d_nt2);
        cudaFree(dxp); cudaFree(dxp_q8); cudaFree(dw_bf); cudaFree(dyp_mpp); cudaFree(dyp_m1); cudaFree(dws);
    }

    // 13e. Verify Trick 1 & Trick 2 Kernels:
    //   - Q8_0 -> Q2_K GPU transcode + qf4_q2_k_4row_m1_l32_kernel vs BF16 dequant & Q8_0 cosine
    //   - M=100 bfloat x bfloat workspace-amortized matmul2d
    //   - M=64 Grouped bfloat x bfloat matmul2d MoE (IQ3_XXS + Q8_0) vs M=1 decode
    //   - M=20 Column-parallel barrier-free GDN recurrence + m=0 / m=1 snapshots vs sequential M=1
    {
        void* dws_big = nullptr;
        const size_t ws_big_bytes = 8 * 1024 * 1024;
        cudaMalloc(&dws_big, ws_big_bytes);
        qf4_bind_workspace_cuda(0, nullptr, dws_big, ws_big_bytes);

        // (i) Q8_0 -> Q2_K GPU transcode + fast M=1 Q2_K GEMV
        {
            const int Nq = 128, Kq = 512;
            const size_t rb_q8 = qf4_ggml_row_bytes(8, Kq);
            const size_t rb_q2 = qf4_ggml_row_bytes(10, Kq);
            uint8_t *dw_q8 = nullptr, *dw_q2 = nullptr;
            uint16_t *dw_q2_bf = nullptr;
            float *dx1 = nullptr, *dy_q8 = nullptr, *dy_q2 = nullptr, *dy_q2_ref = nullptr;
            void *dx1_q8 = nullptr;
            cudaMalloc((void**)&dw_q8, Nq * rb_q8);
            cudaMalloc((void**)&dw_q2, Nq * rb_q2);
            cudaMalloc((void**)&dw_q2_bf, Nq * Kq * sizeof(uint16_t));
            cudaMalloc((void**)&dx1, Kq * sizeof(float));
            cudaMalloc(&dx1_q8, qf4_q8_1_bytes(Kq));
            cudaMalloc((void**)&dy_q8, Nq * sizeof(float));
            cudaMalloc((void**)&dy_q2, Nq * sizeof(float));
            cudaMalloc((void**)&dy_q2_ref, Nq * sizeof(float));

            for (int i = 0; i < Kq; ++i) dx1[i] = 0.35f * std::sin(0.09f * float(i + 1));
            qf4_quantize_q8_1_cuda(dx1, dx1_q8, Kq, 0);

            for (int r = 0; r < Nq; ++r) {
                uint8_t* row = dw_q8 + r * rb_q8;
                for (int b = 0; b < Kq / 32; ++b) {
                    uint8_t* blk = row + b * 34;
                    *(uint16_t*)blk = 0x2C00; // fp16 scale
                    int8_t* qs = (int8_t*)(blk + 2);
                    for (int j = 0; j < 32; ++j) {
                        qs[j] = int8_t(std::round(90.0f * std::cos(0.17f * float(r * 13 + b * 7 + j))));
                    }
                }
            }
            qf4_quantize_q8_0_to_q2_k_cuda(dw_q8, dw_q2, Nq, Kq, 0);
            qf4_dequant_to_bf16_cuda(10, dw_q2, dw_q2_bf, Nq, Kq, 0);
            qf4_project_cuda(8,  dw_q8,    dx1, dx1_q8,  dy_q8,     Nq, Kq, 0);
            qf4_project_cuda(10, dw_q2,    dx1, dx1_q8,  dy_q2,     Nq, Kq, 0);
            qf4_project_cuda(30, dw_q2_bf, dx1, nullptr, dy_q2_ref, Nq, Kq, 0);
            cudaDeviceSynchronize();

            float max_q2_kern_err = 0.0f, max_q2_mag = 0.0f;
            double dot_82 = 0.0, n8 = 0.0, n2 = 0.0;
            for (int i = 0; i < Nq; ++i) {
                max_q2_mag = std::max(max_q2_mag, std::fabs(dy_q2_ref[i]));
                max_q2_kern_err = std::max(max_q2_kern_err, std::fabs(dy_q2[i] - dy_q2_ref[i]));
                dot_82 += double(dy_q8[i]) * double(dy_q2[i]);
                n8 += double(dy_q8[i]) * double(dy_q8[i]);
                n2 += double(dy_q2[i]) * double(dy_q2[i]);
            }
            const float q2_rel = max_q2_kern_err / std::max(1.0f, max_q2_mag);
            const double cos_sim = dot_82 / std::max(1e-12, std::sqrt(n8 * n2));
            std::cout << "       Q8_0->Q2_K Draft Head: q2_gemv_rel_err=" << q2_rel << " cosine_vs_q8_0=" << cos_sim << std::endl;
            TEST_CHECK(q2_rel < 0.015f, "qf4_q2_k_4row_m1_l32_kernel mismatch against dequantized Q2_K");
            TEST_CHECK(cos_sim > 0.94,  "qf4_quantize_q8_0_to_q2_k_cuda cosine similarity unexpectedly low");

            // Also test Q8_0 -> Q4_0 transcode + qf4_q4_0_4row_m1_l16_kernel!
            const size_t rb_q4 = qf4_ggml_row_bytes(2, Kq);
            uint8_t* dw_q4 = nullptr; cudaMalloc((void**)&dw_q4, Nq * rb_q4);
            uint16_t* dw_q4_bf = nullptr; cudaMalloc((void**)&dw_q4_bf, Nq * Kq * sizeof(uint16_t));
            float *dy_q4 = nullptr, *dy_q4_ref = nullptr;
            cudaMalloc((void**)&dy_q4, Nq * sizeof(float));
            cudaMalloc((void**)&dy_q4_ref, Nq * sizeof(float));

            qf4_quantize_q8_0_to_q4_0_cuda(dw_q8, dw_q4, Nq, Kq, 0);
            qf4_dequant_to_bf16_cuda(2, dw_q4, dw_q4_bf, Nq, Kq, 0);
            qf4_project_cuda(2,  dw_q4,    dx1, dx1_q8,  dy_q4,     Nq, Kq, 0);
            qf4_project_cuda(30, dw_q4_bf, dx1, nullptr, dy_q4_ref, Nq, Kq, 0);
            cudaDeviceSynchronize();

            float max_q4_err = 0.0f, max_q4_mag = 0.0f;
            double dot_84 = 0.0, n4 = 0.0;
            for (int i = 0; i < Nq; ++i) {
                max_q4_mag = std::max(max_q4_mag, std::fabs(dy_q4_ref[i]));
                max_q4_err = std::max(max_q4_err, std::fabs(dy_q4[i] - dy_q4_ref[i]));
                dot_84 += double(dy_q8[i]) * double(dy_q4[i]);
                n4     += double(dy_q4[i]) * double(dy_q4[i]);
            }
            const float q4_rel = max_q4_err / std::max(1.0f, max_q4_mag);
            const double cos_84 = dot_84 / std::max(1e-12, std::sqrt(n8 * n4));
            std::cout << "       Q8_0->Q4_0 Draft Head: q4_gemv_rel_err=" << q4_rel << " cosine_vs_q8_0=" << cos_84 << std::endl;
            TEST_CHECK(q4_rel < 0.015f, "qf4_q4_0_4row_m1_l16_kernel mismatch against dequantized Q4_0");
            TEST_CHECK(cos_84 > 0.995,  "qf4_quantize_q8_0_to_q4_0_cuda cosine similarity unexpectedly low");

            cudaFree(dw_q4); cudaFree(dw_q4_bf); cudaFree(dy_q4); cudaFree(dy_q4_ref);
            cudaFree(dw_q8); cudaFree(dw_q2); cudaFree(dw_q2_bf);
            cudaFree(dx1); cudaFree(dx1_q8); cudaFree(dy_q8); cudaFree(dy_q2); cudaFree(dy_q2_ref);
        }

        // (ii) M = 100 bfloat x bfloat workspace-amortized matmul2d
        {
            const int Mb = 100, Nb = 128, Kb = 256;
            const size_t rb8 = qf4_ggml_row_bytes(8, Kb);
            uint8_t* dw8 = nullptr; cudaMalloc((void**)&dw8, Nb * rb8);
            float *dxb = nullptr, *dy_bat = nullptr, *dy_seq = nullptr;
            void *dxb_q8 = nullptr;
            cudaMalloc((void**)&dxb, Mb * Kb * sizeof(float));
            cudaMalloc(&dxb_q8, Mb * qf4_q8_1_bytes(Kb));
            cudaMalloc((void**)&dy_bat, Mb * Nb * sizeof(float));
            cudaMalloc((void**)&dy_seq, Mb * Nb * sizeof(float));

            for (int i = 0; i < Mb * Kb; ++i) dxb[i] = 0.25f * std::cos(0.05f * float(i + 2));
            qf4_quantize_q8_1_cuda(dxb, dxb_q8, Mb * Kb, 0);
            for (int r = 0; r < Nb; ++r) {
                uint8_t* row = dw8 + r * rb8;
                for (size_t b = 0; b < rb8; ++b) row[b] = uint8_t((r * 73 + b * 19 + 3) & 0x7F);
                for (size_t off = 0; off < rb8; off += 34) *(uint16_t*)(row + off) = 0x2D00;
            }
            qf4_project_batchM_cuda(8, dw8, dxb, dxb_q8, dy_bat, Mb, Nb, Kb, 0);
            const size_t q8s = qf4_q8_1_bytes(Kb);
            for (int m = 0; m < Mb; ++m) {
                qf4_project_batchM_cuda(8, dw8, dxb + m * Kb, (const uint8_t*)dxb_q8 + m * q8s, dy_seq + m * Nb, 1, Nb, Kb, 0);
            }
            cudaDeviceSynchronize();
            float max_d = 0.0f, max_m = 0.0f;
            for (int i = 0; i < Mb * Nb; ++i) {
                max_m = std::max(max_m, std::fabs(dy_seq[i]));
                max_d = std::max(max_d, std::fabs(dy_bat[i] - dy_seq[i]));
            }
            const float rel = max_d / std::max(1.0f, max_m);
            std::cout << "       BF16xBF16 Workspace MPP M=100 Q8_0 rel_err=" << rel << std::endl;
            TEST_CHECK(rel < 0.02f, "BF16xBF16 Workspace MPP M=100 mismatch");
            cudaFree(dw8); cudaFree(dxb); cudaFree(dxb_q8); cudaFree(dy_bat); cudaFree(dy_seq);
        }

        // (iii) M = 64 Grouped bfloat x bfloat matmul2d MoE (IQ3_XXS gate/up + Q8_0 down) vs M = 1 Decode
        {
            Qf4Dims dg{};
            dg.hidden_size = 256; dg.hc_count = 4; dg.hc_lowrank = 32;
            dg.n_experts = 8; dg.top_k = 2; dg.moe_inter = 256; dg.shared_inter = 256;
            const int Mg = 64;
            const size_t ge_g = dg.moe_inter * qf4_ggml_row_bytes(18, dg.hidden_size);
            const size_t de_g = dg.hidden_size * qf4_ggml_row_bytes(8, dg.moe_inter);
            const size_t blob_g = ge_g * 2 + de_g;

            uint8_t* dexp_g = nullptr; cudaMalloc((void**)&dexp_g, dg.n_experts * blob_g);
            for (int e = 0; e < dg.n_experts; ++e) {
                uint8_t* p = dexp_g + e * blob_g;
                for (size_t b = 0; b < blob_g; ++b) p[b] = uint8_t((e * 37 + b * 17) & 0x3F);
                for (size_t off = 0; off < ge_g * 2; off += 98) *(uint16_t*)(p + off) = 0x2B00;
                for (size_t off = ge_g * 2; off < blob_g; off += 34) *(uint16_t*)(p + off) = 0x2B00;
            }
            const size_t sh_gu_g = dg.shared_inter * qf4_ggml_row_bytes(8, dg.hidden_size);
            const size_t sh_dn_g = dg.hidden_size * qf4_ggml_row_bytes(8, dg.shared_inter);
            uint8_t *dsh_g = nullptr, *dsh_u = nullptr, *dsh_d = nullptr;
            cudaMalloc((void**)&dsh_g, sh_gu_g); cudaMalloc((void**)&dsh_u, sh_gu_g); cudaMalloc((void**)&dsh_d, sh_dn_g);
            for (size_t b = 0; b < sh_gu_g; ++b) { dsh_g[b] = uint8_t((b * 5) & 0x1F); dsh_u[b] = uint8_t((b * 9) & 0x1F); }
            for (size_t b = 0; b < sh_dn_g; ++b) { dsh_d[b] = uint8_t((b * 13) & 0x1F); }
            for (size_t off = 0; off < sh_gu_g; off += 34) { *(uint16_t*)(dsh_g + off) = 0x2900; *(uint16_t*)(dsh_u + off) = 0x2900; }
            for (size_t off = 0; off < sh_dn_g; off += 34) { *(uint16_t*)(dsh_d + off) = 0x2900; }

            float *dxg = nullptr, *dRg_ref = nullptr, *dRg_mpp = nullptr, *dgates_g = nullptr, *dshgate_g = nullptr, *dsub_g = nullptr, *dscr_g = nullptr, *ddn_g = nullptr, *dtw_g = nullptr;
            void *dxg_q8 = nullptr, *dq8i_g = nullptr;
            int32_t *dti_g = nullptr, *dnt_g = nullptr;
            Qf4MoETileTask* dtt_g = nullptr;

            cudaMalloc((void**)&dxg, Mg * dg.hidden_size * sizeof(float));
            cudaMalloc(&dxg_q8, Mg * qf4_q8_1_bytes(dg.hidden_size));
            cudaMalloc((void**)&dRg_ref, Mg * dg.hc_total() * sizeof(float));
            cudaMalloc((void**)&dRg_mpp, Mg * dg.hc_total() * sizeof(float));
            cudaMalloc((void**)&dgates_g, Mg * dg.hc_count * sizeof(float));
            cudaMalloc((void**)&dshgate_g, Mg * sizeof(float));
            cudaMalloc((void**)&dsub_g, Mg * dg.hidden_size * sizeof(float));
            cudaMalloc((void**)&dscr_g, 256 * 1024 * sizeof(float));
            cudaMalloc((void**)&ddn_g, (dg.top_k + 1) * dg.hidden_size * sizeof(float));
            cudaMalloc(&dq8i_g, 1024 * 1024);
            cudaMalloc((void**)&dti_g, Mg * dg.top_k * sizeof(int32_t));
            cudaMalloc((void**)&dtw_g, Mg * dg.top_k * sizeof(float));
            cudaMalloc((void**)&dtt_g, Mg * dg.top_k * sizeof(Qf4MoETileTask));
            cudaMalloc((void**)&dnt_g, sizeof(int32_t));

            for (int i = 0; i < Mg * dg.hidden_size; ++i) dxg[i] = 0.22f * std::sin(0.03f * float(i + 5));
            qf4_quantize_q8_1_cuda(dxg, dxg_q8, Mg * dg.hidden_size, 0);
            cudaMemset(dRg_ref, 0, Mg * dg.hc_total() * sizeof(float));
            cudaMemset(dRg_mpp, 0, Mg * dg.hc_total() * sizeof(float));
            for (int i = 0; i < Mg * dg.hc_count; ++i) dgates_g[i] = 0.4f + 0.1f * float(i % 3);
            for (int m = 0; m < Mg; ++m) {
                dshgate_g[m] = 0.65f;
                dti_g[m * 2 + 0] = (m * 3) % dg.n_experts;
                dti_g[m * 2 + 1] = (m * 3 + 5) % dg.n_experts;
                dtw_g[m * 2 + 0] = 0.62f;
                dtw_g[m * 2 + 1] = 0.38f;
            }

            const size_t q8_st = qf4_q8_1_bytes(dg.hidden_size);
            for (int m = 0; m < Mg; ++m) {
                qf4_moe_shexp_and_l1_decode_cuda(
                    dg, dxg + m * dg.hidden_size, (const uint8_t*)dxg_q8 + m * q8_st,
                    dsh_g, 8, dsh_u, 8, dsh_d, 8, dexp_g, nullptr, ge_g, ge_g, blob_g,
                    18, 18, 8, dti_g + m * 2, ddn_g, dq8i_g, 0);
                qf4_moe_accum_hc_write_decode_cuda(
                    dg, dRg_ref + m * dg.hc_total(), ddn_g, dtw_g + m * 2, dshgate_g + m, dgates_g + m * dg.hc_count, nullptr, 0);
            }
            qf4_moe_all_vram_smallM_cuda(
                dg, dRg_mpp, dxg, dxg_q8, dgates_g,
                dsh_g, 8, dsh_u, 8, dsh_d, 8, dshgate_g,
                dexp_g, nullptr, ge_g, ge_g, blob_g, 18, 18, 8,
                dti_g, dtw_g, Mg, dtt_g, dnt_g, dsub_g, dscr_g, dq8i_g, 0);
            cudaDeviceSynchronize();

            float max_gd = 0.0f, max_gm = 0.0f;
            for (int i = 0; i < Mg * dg.hc_total(); ++i) {
                max_gm = std::max(max_gm, std::fabs(dRg_ref[i]));
                max_gd = std::max(max_gd, std::fabs(dRg_ref[i] - dRg_mpp[i]));
            }
            const float g_rel = max_gd / std::max(1.0f, max_gm);
            std::cout << "       Grouped MPP MoE M=64 (IQ3_XXS+Q8_0) vs M=1 rel_err=" << g_rel << " max_mag=" << max_gm << std::endl;
            TEST_CHECK(max_gm > 1e-4f && g_rel < 0.03f, "Grouped MPP MoE M=64 mismatch against M=1 decode");

            cudaFree(dexp_g); cudaFree(dsh_g); cudaFree(dsh_u); cudaFree(dsh_d);
            cudaFree(dxg); cudaFree(dxg_q8); cudaFree(dRg_ref); cudaFree(dRg_mpp);
            cudaFree(dgates_g); cudaFree(dshgate_g); cudaFree(dsub_g); cudaFree(dscr_g);
            cudaFree(ddn_g); cudaFree(dq8i_g); cudaFree(dti_g); cudaFree(dtw_g); cudaFree(dtt_g); cudaFree(dnt_g);
        }

        // (iv) M = 20 Column-Parallel Barrier-Free GDN Recurrence + m=0 / m=1 Snapshots vs Sequential M = 1
        {
            Qf4Dims dr{};
            dr.hidden_size = 256; dr.hc_count = 4; dr.hc_lowrank = 32;
            dr.gdn_k_heads = 2; dr.gdn_v_heads = 4; dr.gdn_head_dim = 128; dr.gdn_sigmoid_gate = false;
            const int Mr = 20;
            const int qkv_d = dr.gdn_qkv_dim();
            const int v_d   = dr.gdn_v_dim();
            const size_t ssm_elems = (size_t)dr.gdn_v_heads * dr.gdn_head_dim * dr.gdn_head_dim;
            const size_t conv_elems = 3 * (size_t)qkv_d;

            uint16_t *dw_qkv = nullptr, *dw_z = nullptr, *dw_a = nullptr, *dw_b = nullptr, *dw_out = nullptr;
            float *dw_conv = nullptr, *dssm_a = nullptr, *ddt_b = nullptr, *dssm_n = nullptr;
            cudaMalloc((void**)&dw_qkv, qkv_d * dr.hidden_size * 2);
            cudaMalloc((void**)&dw_z,   v_d   * dr.hidden_size * 2);
            cudaMalloc((void**)&dw_a,   dr.gdn_v_heads * dr.hidden_size * 2);
            cudaMalloc((void**)&dw_b,   dr.gdn_v_heads * dr.hidden_size * 2);
            cudaMalloc((void**)&dw_out, dr.hidden_size * v_d * 2);
            cudaMalloc((void**)&dw_conv, qkv_d * 4 * sizeof(float));
            cudaMalloc((void**)&dssm_a, dr.gdn_v_heads * sizeof(float));
            cudaMalloc((void**)&ddt_b,  dr.gdn_v_heads * sizeof(float));
            cudaMalloc((void**)&dssm_n, dr.gdn_head_dim * sizeof(float));

            for (int i = 0; i < qkv_d * dr.hidden_size; ++i) dw_qkv[i] = __nv_bfloat16::from_float(0.03f * std::sin(0.07f * float(i))).__x;
            for (int i = 0; i < v_d * dr.hidden_size; ++i)   dw_z[i]   = __nv_bfloat16::from_float(0.03f * std::cos(0.05f * float(i))).__x;
            for (int i = 0; i < dr.gdn_v_heads * dr.hidden_size; ++i) {
                dw_a[i] = __nv_bfloat16::from_float(0.02f * std::sin(0.11f * float(i))).__x;
                dw_b[i] = __nv_bfloat16::from_float(0.02f * std::cos(0.13f * float(i))).__x;
            }
            for (int i = 0; i < dr.hidden_size * v_d; ++i) dw_out[i] = __nv_bfloat16::from_float(0.03f * std::sin(0.03f * float(i))).__x;
            for (int i = 0; i < qkv_d * 4; ++i) dw_conv[i] = 0.15f * std::cos(0.19f * float(i));
            for (int i = 0; i < dr.gdn_v_heads; ++i) { dssm_a[i] = -0.25f - 0.05f * float(i); ddt_b[i] = 0.1f; }
            for (int i = 0; i < dr.gdn_head_dim; ++i) dssm_n[i] = 1.0f;

            float *dxr = nullptr, *dy_bat = nullptr, *dy_seq = nullptr, *dscr_r = nullptr;
            float *dconv_b = nullptr, *dssm_b = nullptr, *dconv_s = nullptr, *dssm_s = nullptr;
            float *dconv_m0 = nullptr, *dssm_m0 = nullptr, *dconv_m1 = nullptr, *dssm_m1 = nullptr;
            float *dconv_ref1 = nullptr, *dssm_ref1 = nullptr;
            void *dxr_q8 = nullptr, *dq8s_r = nullptr;

            cudaMalloc((void**)&dxr, Mr * dr.hidden_size * sizeof(float));
            cudaMalloc(&dxr_q8, Mr * qf4_q8_1_bytes(dr.hidden_size));
            cudaMalloc((void**)&dy_bat, Mr * dr.hidden_size * sizeof(float));
            cudaMalloc((void**)&dy_seq, Mr * dr.hidden_size * sizeof(float));
            cudaMalloc((void**)&dscr_r, 512 * 1024 * sizeof(float));
            cudaMalloc(&dq8s_r, 256 * 1024);
            cudaMalloc((void**)&dconv_b, conv_elems * sizeof(float));
            cudaMalloc((void**)&dssm_b,  ssm_elems  * sizeof(float));
            cudaMalloc((void**)&dconv_s, conv_elems * sizeof(float));
            cudaMalloc((void**)&dssm_s,  ssm_elems  * sizeof(float));
            cudaMalloc((void**)&dconv_m0, conv_elems * sizeof(float));
            cudaMalloc((void**)&dssm_m0,  ssm_elems  * sizeof(float));
            cudaMalloc((void**)&dconv_m1, conv_elems * sizeof(float));
            cudaMalloc((void**)&dssm_m1,  ssm_elems  * sizeof(float));
            cudaMalloc((void**)&dconv_ref1, conv_elems * sizeof(float));
            cudaMalloc((void**)&dssm_ref1,  ssm_elems  * sizeof(float));

            for (int i = 0; i < Mr * dr.hidden_size; ++i) dxr[i] = 0.3f * std::sin(0.04f * float(i + 1));
            qf4_quantize_q8_1_cuda(dxr, dxr_q8, Mr * dr.hidden_size, 0);
            cudaMemset(dconv_b, 0, conv_elems * sizeof(float));
            cudaMemset(dssm_b,  0, ssm_elems  * sizeof(float));
            cudaMemset(dconv_s, 0, conv_elems * sizeof(float));
            cudaMemset(dssm_s,  0, ssm_elems  * sizeof(float));

            qf4_gdn_forward_batchM_cuda(
                dr, dxr, dxr_q8,
                dw_qkv, 30, dw_z, 30, dw_a, dw_b, dw_conv, dssm_a, ddt_b, dssm_n, dw_out, 30,
                dconv_b, dssm_b, dy_bat, dscr_r, dq8s_r, Mr, 1e-6f, 0,
                dconv_m0, dssm_m0, dconv_m1, dssm_m1);

            const size_t q8_sr = qf4_q8_1_bytes(dr.hidden_size);
            for (int m = 0; m < Mr; ++m) {
                qf4_gdn_forward_batchM_cuda(
                    dr, dxr + m * dr.hidden_size, (const uint8_t*)dxr_q8 + m * q8_sr,
                    dw_qkv, 30, dw_z, 30, dw_a, dw_b, dw_conv, dssm_a, ddt_b, dssm_n, dw_out, 30,
                    dconv_s, dssm_s, dy_seq + m * dr.hidden_size, dscr_r, dq8s_r, 1, 1e-6f, 0);
                if (m == 1) {
                    cudaMemcpy(dconv_ref1, dconv_s, conv_elems * sizeof(float), cudaMemcpyDeviceToDevice);
                    cudaMemcpy(dssm_ref1,  dssm_s,  ssm_elems  * sizeof(float), cudaMemcpyDeviceToDevice);
                }
            }
            cudaDeviceSynchronize();

            float max_yd = 0.0f, max_ym = 0.0f, max_m1_ssm_d = 0.0f, max_m1_conv_d = 0.0f;
            for (int i = 0; i < Mr * dr.hidden_size; ++i) {
                max_ym = std::max(max_ym, std::fabs(dy_seq[i]));
                max_yd = std::max(max_yd, std::fabs(dy_bat[i] - dy_seq[i]));
            }
            for (size_t i = 0; i < conv_elems; ++i) max_m1_conv_d = std::max(max_m1_conv_d, std::fabs(dconv_m1[i] - dconv_ref1[i]));
            for (size_t i = 0; i < ssm_elems; ++i)  max_m1_ssm_d  = std::max(max_m1_ssm_d,  std::fabs(dssm_m1[i]  - dssm_ref1[i]));
            const float y_rel = max_yd / std::max(1.0f, max_ym);
            std::cout << "       GDN ColPar M=20 vs M=1 rel_err=" << y_rel
                      << " m1_conv_diff=" << max_m1_conv_d << " m1_ssm_diff=" << max_m1_ssm_d << std::endl;
            TEST_CHECK(max_ym > 1e-4f && y_rel < 0.015f, "GDN ColPar M=20 output mismatch");
            TEST_CHECK(max_m1_conv_d < 5e-4f && max_m1_ssm_d < 1e-3f, "GDN m=1 recurrent snapshot mismatch");

            cudaFree(dw_qkv); cudaFree(dw_z); cudaFree(dw_a); cudaFree(dw_b); cudaFree(dw_out);
            cudaFree(dw_conv); cudaFree(dssm_a); cudaFree(ddt_b); cudaFree(dssm_n);
            cudaFree(dxr); cudaFree(dxr_q8); cudaFree(dy_bat); cudaFree(dy_seq); cudaFree(dscr_r); cudaFree(dq8s_r);
            cudaFree(dconv_b); cudaFree(dssm_b); cudaFree(dconv_s); cudaFree(dssm_s);
            cudaFree(dconv_m0); cudaFree(dssm_m0); cudaFree(dconv_m1); cudaFree(dssm_m1);
            cudaFree(dconv_ref1); cudaFree(dssm_ref1);
        }

        // (v) M = 12 GQA-8 Cooperative 8KB-SRAM QSA FlashAttention + Batched Sparse Indexer vs M = 1
        {
            Qf4Dims dq{};
            dq.hidden_size = 256; dq.hc_count = 4; dq.hc_lowrank = 32;
            dq.qsa_q_heads = 16; dq.qsa_kv_heads = 2; dq.qsa_head_dim = 256;
            dq.rope_dim = 64; dq.rope_theta = 10000.0f; dq.mrope_sec_t = 16; dq.mrope_sec_h = 8; dq.mrope_sec_w = 8;
            dq.idx_q_heads = 4; dq.idx_head_dim = 64; dq.idx_block_size = 2; dq.idx_topk = 4;
            const int Mq = 12, max_seq_q = 64;
            const int q_dim = dq.qsa_q_dim();
            const int kv_dim = dq.qsa_kv_dim();
            const size_t tail_elems = (size_t)dq.idx_block_size * (dq.idx_head_dim + 3);
            const size_t pool_elems = (size_t)(max_seq_q / dq.idx_block_size) * dq.idx_head_dim;

            uint16_t *dw_q = nullptr, *dw_k = nullptr, *dw_v = nullptr, *dw_o = nullptr, *dw_iq = nullptr, *dw_ik = nullptr;
            float *dq_n = nullptr, *dk_n = nullptr, *diq_n = nullptr, *dik_n = nullptr;
            cudaMalloc((void**)&dw_q,  2 * q_dim * dq.hidden_size * 2);
            cudaMalloc((void**)&dw_k,  kv_dim * dq.hidden_size * 2);
            cudaMalloc((void**)&dw_v,  kv_dim * dq.hidden_size * 2);
            cudaMalloc((void**)&dw_o,  dq.hidden_size * q_dim * 2);
            cudaMalloc((void**)&dw_iq, dq.idx_q_heads * dq.idx_head_dim * dq.hidden_size * 2);
            cudaMalloc((void**)&dw_ik, dq.idx_head_dim * dq.hidden_size * 2);
            cudaMalloc((void**)&dq_n,  dq.qsa_head_dim * sizeof(float));
            cudaMalloc((void**)&dk_n,  dq.qsa_head_dim * sizeof(float));
            cudaMalloc((void**)&diq_n, dq.idx_head_dim * sizeof(float));
            cudaMalloc((void**)&dik_n, dq.idx_head_dim * sizeof(float));

            for (int i = 0; i < 2 * q_dim * dq.hidden_size; ++i) dw_q[i] = __nv_bfloat16::from_float(0.03f * std::sin(0.05f * float(i))).__x;
            for (int i = 0; i < kv_dim * dq.hidden_size; ++i) {
                dw_k[i] = __nv_bfloat16::from_float(0.03f * std::cos(0.07f * float(i))).__x;
                dw_v[i] = __nv_bfloat16::from_float(0.03f * std::sin(0.09f * float(i))).__x;
            }
            for (int i = 0; i < dq.hidden_size * q_dim; ++i) dw_o[i] = __nv_bfloat16::from_float(0.02f * std::cos(0.03f * float(i))).__x;
            for (int i = 0; i < dq.idx_q_heads * dq.idx_head_dim * dq.hidden_size; ++i) dw_iq[i] = __nv_bfloat16::from_float(0.04f * std::sin(0.11f * float(i))).__x;
            for (int i = 0; i < dq.idx_head_dim * dq.hidden_size; ++i) dw_ik[i] = __nv_bfloat16::from_float(0.04f * std::cos(0.13f * float(i))).__x;
            for (int i = 0; i < dq.qsa_head_dim; ++i) { dq_n[i] = 1.0f; dk_n[i] = 1.0f; }
            for (int i = 0; i < dq.idx_head_dim; ++i) { diq_n[i] = 1.0f; dik_n[i] = 1.0f; }

            uint16_t *dkc_b = nullptr, *dvc_b = nullptr, *dkc_s = nullptr, *dvc_s = nullptr;
            float *dpool_b = nullptr, *dtail_b = nullptr, *dpool_s = nullptr, *dtail_s = nullptr;
            float *dtail_m0 = nullptr, *dtail_m1 = nullptr, *dtail_ref1 = nullptr;
            float *dxq = nullptr, *dyq_b = nullptr, *dyq_s = nullptr, *dscr_q = nullptr;
            int32_t *dsel_q = nullptr;
            void *dxq_q8 = nullptr, *dq8s_q = nullptr;

            cudaMalloc((void**)&dkc_b, max_seq_q * kv_dim * 2);
            cudaMalloc((void**)&dvc_b, max_seq_q * kv_dim * 2);
            cudaMalloc((void**)&dkc_s, max_seq_q * kv_dim * 2);
            cudaMalloc((void**)&dvc_s, max_seq_q * kv_dim * 2);
            cudaMalloc((void**)&dpool_b, pool_elems * sizeof(float));
            cudaMalloc((void**)&dtail_b, tail_elems * sizeof(float));
            cudaMalloc((void**)&dpool_s, pool_elems * sizeof(float));
            cudaMalloc((void**)&dtail_s, tail_elems * sizeof(float));
            cudaMalloc((void**)&dtail_m0, tail_elems * sizeof(float));
            cudaMalloc((void**)&dtail_m1, tail_elems * sizeof(float));
            cudaMalloc((void**)&dtail_ref1, tail_elems * sizeof(float));
            cudaMalloc((void**)&dxq, Mq * dq.hidden_size * sizeof(float));
            cudaMalloc(&dxq_q8, Mq * qf4_q8_1_bytes(dq.hidden_size));
            cudaMalloc((void**)&dyq_b, Mq * dq.hidden_size * sizeof(float));
            cudaMalloc((void**)&dyq_s, Mq * dq.hidden_size * sizeof(float));
            cudaMalloc((void**)&dscr_q, 1024 * 1024 * sizeof(float));
            cudaMalloc((void**)&dsel_q, Mq * 32 * sizeof(int32_t));
            cudaMalloc(&dq8s_q, 256 * 1024);

            for (int i = 0; i < Mq * dq.hidden_size; ++i) dxq[i] = 0.28f * std::cos(0.06f * float(i + 3));
            qf4_quantize_q8_1_cuda(dxq, dxq_q8, Mq * dq.hidden_size, 0);
            cudaMemset(dpool_b, 0, pool_elems * sizeof(float));
            cudaMemset(dtail_b, 0, tail_elems * sizeof(float));
            cudaMemset(dpool_s, 0, pool_elems * sizeof(float));
            cudaMemset(dtail_s, 0, tail_elems * sizeof(float));

            qf4_qsa_forward_batchM_cuda(
                dq, dxq, dxq_q8,
                dw_q, 30, dw_k, 30, dw_v, 30, dq_n, dk_n, dw_o, 30,
                dw_iq, dw_ik, diq_n, dik_n,
                dkc_b, dvc_b, dpool_b, dtail_b,
                0, nullptr, Mq, max_seq_q,
                dyq_b, dscr_q, dsel_q, dq8s_q, 1e-6f, 0,
                dtail_m0, dtail_m1);

            const size_t q8_sq = qf4_q8_1_bytes(dq.hidden_size);
            for (int m = 0; m < Mq; ++m) {
                qf4_qsa_forward_batchM_cuda(
                    dq, dxq + m * dq.hidden_size, (const uint8_t*)dxq_q8 + m * q8_sq,
                    dw_q, 30, dw_k, 30, dw_v, 30, dq_n, dk_n, dw_o, 30,
                    dw_iq, dw_ik, diq_n, dik_n,
                    dkc_s, dvc_s, dpool_s, dtail_s,
                    m, nullptr, 1, max_seq_q,
                    dyq_s + m * dq.hidden_size, dscr_q, dsel_q, dq8s_q, 1e-6f, 0);
                if (m == 1) {
                    cudaMemcpy(dtail_ref1, dtail_s, tail_elems * sizeof(float), cudaMemcpyDeviceToDevice);
                }
            }
            cudaDeviceSynchronize();

            float max_qsa_d = 0.0f, max_qsa_m = 0.0f, max_tail1_d = 0.0f;
            for (int i = 0; i < Mq * dq.hidden_size; ++i) {
                max_qsa_m = std::max(max_qsa_m, std::fabs(dyq_s[i]));
                max_qsa_d = std::max(max_qsa_d, std::fabs(dyq_b[i] - dyq_s[i]));
            }
            for (size_t i = 0; i < tail_elems; ++i) max_tail1_d = std::max(max_tail1_d, std::fabs(dtail_m1[i] - dtail_ref1[i]));
            const float qsa_rel = max_qsa_d / std::max(1.0f, max_qsa_m);
            std::cout << "       QSA GQA8 + Batched Sparse Indexer M=12 vs M=1 rel_err=" << qsa_rel
                      << " m1_tail_diff=" << max_tail1_d << std::endl;
            TEST_CHECK(max_qsa_m > 1e-4f && qsa_rel < 0.015f, "QSA GQA8 + Batched Sparse Indexer M=12 mismatch");
            TEST_CHECK(max_tail1_d < 5e-4f, "QSA m=1 idx_tail snapshot mismatch");

            cudaFree(dw_q); cudaFree(dw_k); cudaFree(dw_v); cudaFree(dw_o); cudaFree(dw_iq); cudaFree(dw_ik);
            cudaFree(dq_n); cudaFree(dk_n); cudaFree(diq_n); cudaFree(dik_n);
            cudaFree(dkc_b); cudaFree(dvc_b); cudaFree(dkc_s); cudaFree(dvc_s);
            cudaFree(dpool_b); cudaFree(dtail_b); cudaFree(dpool_s); cudaFree(dtail_s);
            cudaFree(dtail_m0); cudaFree(dtail_m1); cudaFree(dtail_ref1);
            cudaFree(dxq); cudaFree(dxq_q8); cudaFree(dyq_b); cudaFree(dyq_s); cudaFree(dscr_q); cudaFree(dsel_q); cudaFree(dq8s_q);
        }

        qf4_bind_workspace_cuda(0, nullptr, nullptr, 0);
        cudaFree(dws_big);
    }

    for (int e = 0; e < d.n_experts; ++e) cudaFree(d_sep_exp[e]);
    cudaFree(d_contig_exp); cudaFree(d_exp_table);
    cudaFree(d_sh_g); cudaFree(d_sh_u); cudaFree(d_sh_d);
    cudaFree(d_top_idx); cudaFree(d_top_w);
    cudaFree(d_down_contig); cudaFree(d_down_table); cudaFree(d_q8_interm);
    cudaFree(d_logits); cudaFree(d_arg_sc); cudaFree(d_ids);
    cudaFree(d_x); cudaFree(d_xq8); cudaFree(d_wbf); cudaFree(d_yq); cudaFree(d_yref);
    std::cout << "       PASS: Qwen4 Family (qf4_*) Native Metal Kernels" << std::endl;
    return true;
}

bool test_nemotron_kernels() {
    std::cout << "[TEST] 14. Nemotron-3.5 / Bolt Native Metal Kernels..." << std::endl;

    // 14a. NVFP4 Dequant vs Batch GEMM & ReLU2
    {
        const int M = 3, N = 32, K = 64;
        const float scale_2 = 0.5f;
        __nv_bfloat16 *d_A = nullptr, *d_deq = nullptr, *d_out = nullptr, *d_out_r2 = nullptr;
        uint8_t *d_w = nullptr, *d_sfp8 = nullptr;
        cudaMalloc((void**)&d_A, M * K * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_w, N * (K / 2));
        cudaMalloc((void**)&d_sfp8, N * (K / 16));
        cudaMalloc((void**)&d_deq, N * K * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_out, M * N * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_out_r2, M * N * sizeof(__nv_bfloat16));

        for (int i = 0; i < M * K; ++i) d_A[i] = __nv_bfloat16::from_float(0.2f * std::sin(0.17f * float(i + 1)));
        for (int i = 0; i < N * (K / 2); ++i) d_w[i] = uint8_t((i * 73 + 19) & 0xFF);
        // Valid positive FP8_E4M3 scales (0x38 = 1.0, 0x30 = 0.5, 0x34 = 0.75)
        const uint8_t fp8_vals[4] = {0x30, 0x34, 0x38, 0x3C};
        for (int i = 0; i < N * (K / 16); ++i) d_sfp8[i] = fp8_vals[i & 3];

        nvfp4_dequant_cuda(d_deq, d_w, d_sfp8, scale_2, N, K, 0);
        gemm_nvfp4_batch_cuda(d_out, d_A, d_w, d_sfp8, scale_2, M, N, K, 0);
        gemm_nvfp4_relu2_batch_cuda(d_out_r2, d_A, d_w, d_sfp8, scale_2, M, N, K, 0);
        cudaDeviceSynchronize();

        float max_err = 0.0f, max_r2_err = 0.0f;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (int k = 0; k < K; ++k) {
                    ref += d_A[m * K + k].to_float() * d_deq[n * K + k].to_float();
                }
                float ref_r2 = (ref > 0.0f) ? (ref * ref) : 0.0f;
                max_err = std::max(max_err, std::fabs(d_out[m * N + n].to_float() - ref));
                max_r2_err = std::max(max_r2_err, std::fabs(d_out_r2[m * N + n].to_float() - ref_r2) / std::max(1.0f, ref_r2));
            }
        }
        std::cout << "       NVFP4 GEMM vs Dequant max_err=" << max_err << " relu2_rel_err=" << max_r2_err << std::endl;
        TEST_CHECK(max_err < 0.05f && max_r2_err < 0.03f, "NVFP4 GEMM / ReLU2 mismatch");
        cudaFree(d_A); cudaFree(d_w); cudaFree(d_sfp8); cudaFree(d_deq); cudaFree(d_out); cudaFree(d_out_r2);

        // Also test Apple M6 MPP matmul2d path at M=19, N=72, K=64 (non-multiple of 32/64 tiles!)
        const int M_mpp = 19, N_mpp = 72, K_mpp = 64;
        cudaMalloc((void**)&d_A, M_mpp * K_mpp * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_w, N_mpp * (K_mpp / 2));
        cudaMalloc((void**)&d_sfp8, N_mpp * (K_mpp / 16));
        cudaMalloc((void**)&d_deq, N_mpp * K_mpp * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_out, M_mpp * N_mpp * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_out_r2, M_mpp * N_mpp * sizeof(__nv_bfloat16));
        for (int i = 0; i < M_mpp * K_mpp; ++i) d_A[i] = __nv_bfloat16::from_float(0.2f * std::sin(0.13f * float(i + 1)));
        for (int i = 0; i < N_mpp * (K_mpp / 2); ++i) d_w[i] = uint8_t((i * 73 + 19) & 0xFF);
        for (int i = 0; i < N_mpp * (K_mpp / 16); ++i) d_sfp8[i] = fp8_vals[i & 3];
        nvfp4_dequant_cuda(d_deq, d_w, d_sfp8, scale_2, N_mpp, K_mpp, 0);
        gemm_nvfp4_batch_cuda(d_out, d_A, d_w, d_sfp8, scale_2, M_mpp, N_mpp, K_mpp, 0);
        gemm_nvfp4_relu2_batch_cuda(d_out_r2, d_A, d_w, d_sfp8, scale_2, M_mpp, N_mpp, K_mpp, 0);
        cudaDeviceSynchronize();

        float mpp_err = 0.0f, mpp_r2_err = 0.0f;
        for (int m = 0; m < M_mpp; ++m) {
            for (int n = 0; n < N_mpp; ++n) {
                float ref = 0.0f;
                for (int k = 0; k < K_mpp; ++k) ref += d_A[m * K_mpp + k].to_float() * d_deq[n * K_mpp + k].to_float();
                float ref_r2 = (ref > 0.0f) ? (ref * ref) : 0.0f;
                mpp_err = std::max(mpp_err, std::fabs(d_out[m * N_mpp + n].to_float() - ref));
                mpp_r2_err = std::max(mpp_r2_err, std::fabs(d_out_r2[m * N_mpp + n].to_float() - ref_r2) / std::max(1.0f, ref_r2));
            }
        }
        std::cout << "       NVFP4 MPP GEMM (M=19,N=72,K=64) max_err=" << mpp_err << " relu2_rel_err=" << mpp_r2_err << std::endl;
        TEST_CHECK(mpp_err < 0.06f && mpp_r2_err < 0.04f, "NVFP4 MPP GEMM / ReLU2 mismatch");
        cudaFree(d_A); cudaFree(d_w); cudaFree(d_sfp8); cudaFree(d_deq); cudaFree(d_out); cudaFree(d_out_r2);
    }

    // 14b. Q8_0 Dequant vs Batch GEMM (verifying (M, N, K) parameter order!)
    {
        const int M = 3, N = 24, K = 64;
        __nv_bfloat16 *d_A = nullptr, *d_deq = nullptr, *d_out = nullptr;
        block_q8_0* d_w = nullptr;
        cudaMalloc((void**)&d_A, M * K * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_w, N * (K / 32) * sizeof(block_q8_0));
        cudaMalloc((void**)&d_deq, N * K * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_out, M * N * sizeof(__nv_bfloat16));

        for (int i = 0; i < M * K; ++i) d_A[i] = __nv_bfloat16::from_float(0.15f * std::cos(0.11f * float(i)));
        for (int b = 0; b < N * (K / 32); ++b) {
            uint16_t h_d = 0x2C00; // 0.0625 in FP16
            std::memcpy(&d_w[b].d, &h_d, 2);
            for (int j = 0; j < 32; ++j) d_w[b].qs[j] = int8_t(((b * 13 + j * 7) % 21) - 10);
        }
        q8_0_dequant_cuda(d_deq, d_w, N, K, 0);
        gemm_q8_0_batch_cuda(d_out, d_A, d_w, M, N, K, 0);
        cudaDeviceSynchronize();

        float max_err = 0.0f;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (int k = 0; k < K; ++k) ref += d_A[m * K + k].to_float() * d_deq[n * K + k].to_float();
                max_err = std::max(max_err, std::fabs(d_out[m * N + n].to_float() - ref));
            }
        }
        std::cout << "       Q8_0 Batch GEMM (M,N,K) max_err=" << max_err << std::endl;
        TEST_CHECK(max_err < 0.05f, "Q8_0 Batch GEMM mismatch");
        cudaFree(d_A); cudaFree(d_w); cudaFree(d_deq); cudaFree(d_out);
    }

    // 14c. Sigmoid Top-6 Routing + Token Binning + Binned vs Unbinned NVFP4 & IQ2_XXS MoE
    {
        const int M = 3, n_experts = 8, top_k = 4, K = 256, N = 32;
        __nv_bfloat16* d_scores = nullptr; cudaMalloc((void**)&d_scores, M * n_experts * sizeof(__nv_bfloat16));
        float* d_bias = nullptr;           cudaMalloc((void**)&d_bias, n_experts * sizeof(float));
        int32_t* d_topk_ids = nullptr;     cudaMalloc((void**)&d_topk_ids, M * top_k * sizeof(int32_t));
        float* d_topk_w = nullptr;         cudaMalloc((void**)&d_topk_w, M * top_k * sizeof(float));
        for (int e = 0; e < n_experts; ++e) d_bias[e] = 0.01f * float(e);
        for (int i = 0; i < M * n_experts; ++i) d_scores[i] = __nv_bfloat16::from_float(0.4f * std::sin(float(i * 3 + 1)));

        moe_route_top6_from_bf16_batch_cuda(d_topk_ids, d_topk_w, d_scores, d_bias, M, n_experts, top_k, 2.5f, 0);
        int32_t *d_offsets = nullptr, *d_tok_idx = nullptr, *d_tok_slot = nullptr;
        cudaMalloc((void**)&d_offsets, (n_experts + 1) * sizeof(int32_t));
        cudaMalloc((void**)&d_tok_idx, M * top_k * sizeof(int32_t));
        cudaMalloc((void**)&d_tok_slot, M * top_k * sizeof(int32_t));
        moe_bin_tokens_cuda(d_offsets, d_tok_idx, d_tok_slot, d_topk_ids, M * top_k, top_k, n_experts, 0);
        cudaDeviceSynchronize();

        for (int m = 0; m < M; ++m) {
            float wsum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                TEST_CHECK(d_topk_ids[m * top_k + k] >= 0 && d_topk_ids[m * top_k + k] < n_experts, "Invalid routed expert id");
                wsum += d_topk_w[m * top_k + k];
            }
            TEST_CHECK(std::fabs(wsum - 2.5f) < 1e-3f, "Nemotron sigmoid router weight sum != routed_scale");
        }
        TEST_CHECK(d_offsets[n_experts] == M * top_k, "moe_bin_tokens total count mismatch");

        // Compare Binned vs Unbinned NVFP4 MoE
        size_t nv_up_w = (size_t)N * (K / 2), nv_up_s = (size_t)N * (K / 16);
        size_t nv_dn_w = (size_t)K * (N / 2), nv_dn_s = (size_t)K * (N / 16);
        size_t nv_blob = nv_up_w + nv_up_s + nv_dn_w + nv_dn_s;
        uint8_t* nv_exp[8];
        const void** d_nv_ptrs = nullptr; cudaMalloc((void**)&d_nv_ptrs, n_experts * sizeof(void*));
        float* d_scales = nullptr;        cudaMalloc((void**)&d_scales, n_experts * 2 * sizeof(float));
        for (int e = 0; e < n_experts; ++e) {
            cudaMalloc((void**)&nv_exp[e], nv_blob);
            for (size_t b = 0; b < nv_up_w; ++b) nv_exp[e][b] = uint8_t((e * 31 + b * 17) & 0xFF);
            for (size_t b = 0; b < nv_up_s; ++b) nv_exp[e][nv_up_w + b] = 0x30;
            for (size_t b = 0; b < nv_dn_w; ++b) nv_exp[e][nv_up_w + nv_up_s + b] = uint8_t((e * 19 + b * 23) & 0xFF);
            for (size_t b = 0; b < nv_dn_s; ++b) nv_exp[e][nv_up_w + nv_up_s + nv_dn_w + b] = 0x30;
            d_nv_ptrs[e] = nv_exp[e];
            d_scales[e * 2 + 0] = 0.25f;
            d_scales[e * 2 + 1] = 0.25f;
        }
        __nv_bfloat16 *d_hin = nullptr, *d_gate_u = nullptr, *d_gate_b = nullptr, *d_hout_u = nullptr, *d_hout_b = nullptr;
        cudaMalloc((void**)&d_hin, M * K * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_gate_u, M * top_k * N * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_gate_b, M * top_k * N * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_hout_u, M * K * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_hout_b, M * K * sizeof(__nv_bfloat16));
        for (int i = 0; i < M * K; ++i) {
            d_hin[i] = __nv_bfloat16::from_float(0.2f * std::cos(0.09f * float(i)));
            d_hout_u[i] = __nv_bfloat16::from_float(0.1f);
            d_hout_b[i] = __nv_bfloat16::from_float(0.1f);
        }

        // Unbinned vs Binned NVFP4
        moe_nemotron_up_relu2_batch_cuda(d_gate_u, d_hin, d_topk_ids, nullptr, nullptr, nullptr, d_nv_ptrs, d_scales, M, N, K, 0, top_k, n_experts, 0);
        moe_nemotron_down_scaled_residual_batch_cuda(d_hout_u, d_gate_u, d_topk_ids, d_topk_w, nullptr, nullptr, nullptr, d_nv_ptrs, d_scales, M, K, N, 0, top_k, n_experts, 0, 0, 0);
        moe_nemotron_up_relu2_batch_cuda(d_gate_b, d_hin, d_topk_ids, d_offsets, d_tok_idx, d_tok_slot, d_nv_ptrs, d_scales, M, N, K, 0, top_k, n_experts, 0);
        moe_nemotron_down_scaled_residual_batch_cuda(d_hout_b, d_gate_b, d_topk_ids, d_topk_w, d_offsets, d_tok_idx, d_tok_slot, d_nv_ptrs, d_scales, M, K, N, 0, top_k, n_experts, 0, 0, 0);
        cudaDeviceSynchronize();

        float nv_diff = 0.0f;
        for (int i = 0; i < M * K; ++i) nv_diff = std::max(nv_diff, std::fabs(d_hout_u[i].to_float() - d_hout_b[i].to_float()));
        std::cout << "       Nemotron NVFP4 Binned vs Unbinned MoE diff=" << nv_diff << std::endl;
        TEST_CHECK(nv_diff < 0.03f, "Nemotron NVFP4 Binned vs Unbinned MoE mismatch");

        // Compare Binned vs M1 IQ2_XXS MoE (use K_iq=256, N_iq=256 so down_proj K=256 is >= 1 IQ2_XXS block)
        const int N_iq = 256;
        size_t iq_up_b = (size_t)N_iq * (K / 256) * 66ULL;
        size_t iq_dn_b = (size_t)K * (N_iq / 256) * 66ULL;
        uint8_t* iq_exp[8];
        const void** d_iq_ptrs = nullptr; cudaMalloc((void**)&d_iq_ptrs, n_experts * sizeof(void*));
        for (int e = 0; e < n_experts; ++e) {
            cudaMalloc((void**)&iq_exp[e], iq_up_b + iq_dn_b);
            for (size_t b = 0; b < iq_up_b + iq_dn_b; ++b) iq_exp[e][b] = uint8_t((e * 41 + b * 13) & 0x3F);
            for (size_t off = 0; off < iq_up_b + iq_dn_b; off += 66) *(uint16_t*)(iq_exp[e] + off) = 0x2C00;
            d_iq_ptrs[e] = iq_exp[e];
        }
        __nv_bfloat16 *d_iq_gu = nullptr, *d_iq_gb = nullptr;
        cudaMalloc((void**)&d_iq_gu, M * top_k * N_iq * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_iq_gb, M * top_k * N_iq * sizeof(__nv_bfloat16));
        for (int i = 0; i < M * K; ++i) {
            d_hout_u[i] = __nv_bfloat16::from_float(0.0f);
            d_hout_b[i] = __nv_bfloat16::from_float(0.0f);
        }
        moe_iq2_xxs_up_relu2_m1_cuda(d_iq_gu, d_hin, d_topk_ids, d_iq_ptrs, d_scales, N_iq, K, 0, top_k, n_experts, M);
        moe_iq2_xxs_down_scaled_residual_m1_cuda(d_hout_u, d_iq_gu, d_topk_ids, d_topk_w, d_iq_ptrs, d_scales, K, N_iq, 0, top_k, n_experts, iq_up_b, M);
        moe_iq2_xxs_binned_up_relu2_batch_cuda(d_iq_gb, d_hin, d_offsets, d_tok_idx, d_tok_slot, d_iq_ptrs, d_scales, M, N_iq, K, 0, top_k, n_experts);
        moe_iq2_xxs_binned_down_scaled_residual_batch_cuda(d_hout_b, d_iq_gb, d_topk_w, d_offsets, d_tok_idx, d_tok_slot, d_iq_ptrs, d_scales, M, K, N_iq, 0, top_k, n_experts, iq_up_b);
        cudaDeviceSynchronize();

        float iq_diff = 0.0f, iq_energy = 0.0f, iq_max_mag = 0.0f;
        for (int i = 0; i < M * K; ++i) {
            iq_diff = std::max(iq_diff, std::fabs(d_hout_u[i].to_float() - d_hout_b[i].to_float()));
            iq_max_mag = std::max(iq_max_mag, std::fabs(d_hout_u[i].to_float()));
            iq_energy += d_hout_b[i].to_float() * d_hout_b[i].to_float();
        }
        float iq_rel = iq_diff / std::max(1.0f, iq_max_mag);
        std::cout << "       Nemotron Bolt IQ2_XXS Binned vs M1 MoE diff=" << iq_diff
                  << " rel_err=" << iq_rel << " energy=" << iq_energy << std::endl;
        TEST_CHECK(iq_rel < 0.02f && iq_energy > 1e-5f, "Nemotron IQ2_XXS Binned vs M1 MoE mismatch");

        for (int e = 0; e < n_experts; ++e) { cudaFree(nv_exp[e]); cudaFree(iq_exp[e]); }
        cudaFree(d_nv_ptrs); cudaFree(d_iq_ptrs); cudaFree(d_scales);
        cudaFree(d_hin); cudaFree(d_gate_u); cudaFree(d_gate_b); cudaFree(d_hout_u); cudaFree(d_hout_b);
        cudaFree(d_iq_gu); cudaFree(d_iq_gb);
        cudaFree(d_scores); cudaFree(d_bias); cudaFree(d_topk_ids); cudaFree(d_topk_w);
        cudaFree(d_offsets); cudaFree(d_tok_idx); cudaFree(d_tok_slot);
    }

    // 14d. Nemotron-H NoPE GQA FP8 Attention (rope_theta = 0.0f at pos = 0)
    {
        const int n_q = 8, n_kv = 2, hd = 128, max_seq = 16, M = 2;
        __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
        uint8_t *d_kc = nullptr, *d_vc = nullptr;
        cudaMalloc((void**)&d_q, M * n_q * hd * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_k, M * n_kv * hd * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_v, M * n_kv * hd * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_out, M * n_q * hd * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_kc, max_seq * n_kv * hd);
        cudaMalloc((void**)&d_vc, max_seq * n_kv * hd);
        for (int i = 0; i < M * n_q * hd; ++i) d_q[i] = __nv_bfloat16::from_float(0.1f * ((i % 9) - 4));
        for (int i = 0; i < M * n_kv * hd; ++i) {
            d_k[i] = __nv_bfloat16::from_float(0.1f * ((i % 7) - 3));
            d_v[i] = __nv_bfloat16::from_float(0.2f * ((i % 5) + 1));
        }
        qwen2_gqa_decode_fp8_batch_cuda(d_out, d_q, d_k, d_v, nullptr, nullptr, d_kc, d_vc, n_q, n_kv, hd, nullptr, 0, M, max_seq, 0.0f, 1e-6f, nullptr, 0);
        cudaDeviceSynchronize();
        float norm = 0.0f;
        for (int i = 0; i < M * n_q * hd; ++i) {
            float v = d_out[i].to_float();
            TEST_CHECK(std::isfinite(v), "NoPE GQA produced NaN/Inf at pos=0 with rope_theta=0");
            norm += v * v;
        }
        std::cout << "       Nemotron-H NoPE GQA FP8 norm=" << std::sqrt(norm) << std::endl;
        TEST_CHECK(norm > 0.1f, "NoPE GQA output unexpectedly zero");
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out); cudaFree(d_kc); cudaFree(d_vc);
    }

    // 14e. Nemotron Mamba-2 Sequential Step vs Batch Step + Speculative Slot Snapshots
    {
        const int nh = 8, hd = 64, M = 3;
        const int inter = nh * hd;             // 512
        const int conv_ch = inter + 2048;      // 2560
        const int in_stride = inter + conv_ch + nh; // 3080
        __nv_bfloat16 *d_in = nullptr, *d_cw = nullptr, *d_cb = nullptr, *d_alog = nullptr, *d_D = nullptr, *d_dt = nullptr, *d_nw = nullptr;
        __nv_bfloat16 *d_cs_seq = nullptr, *d_cs_bat = nullptr, *d_cs_s0 = nullptr, *d_cs_s1 = nullptr, *d_cs_s2 = nullptr;
        __nv_bfloat16 *d_cs_ref0 = nullptr, *d_out_seq = nullptr, *d_out_bat = nullptr;
        float *d_ssm_seq = nullptr, *d_ssm_bat = nullptr, *d_ssm_s0 = nullptr, *d_ssm_s1 = nullptr, *d_ssm_s2 = nullptr, *d_ssm_ref0 = nullptr;

        cudaMalloc((void**)&d_in, M * in_stride * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_cw, conv_ch * 4 * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_cb, conv_ch * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_alog, nh * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_D, nh * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_dt, nh * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_nw, inter * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_cs_seq, conv_ch * 4 * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_cs_bat, conv_ch * 4 * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_cs_s0,  conv_ch * 4 * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_cs_s1,  conv_ch * 4 * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_cs_s2,  conv_ch * 4 * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_cs_ref0, conv_ch * 4 * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_ssm_seq, inter * 128 * sizeof(float));
        cudaMalloc((void**)&d_ssm_bat, inter * 128 * sizeof(float));
        cudaMalloc((void**)&d_ssm_s0,  inter * 128 * sizeof(float));
        cudaMalloc((void**)&d_ssm_s1,  inter * 128 * sizeof(float));
        cudaMalloc((void**)&d_ssm_s2,  inter * 128 * sizeof(float));
        cudaMalloc((void**)&d_ssm_ref0, inter * 128 * sizeof(float));
        cudaMalloc((void**)&d_out_seq, M * inter * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_out_bat, M * inter * sizeof(__nv_bfloat16));

        for (int i = 0; i < M * in_stride; ++i) d_in[i] = __nv_bfloat16::from_float(0.15f * std::sin(0.07f * float(i + 1)));
        for (int i = 0; i < conv_ch * 4; ++i) {
            d_cw[i] = __nv_bfloat16::from_float(0.1f * std::cos(0.13f * float(i)));
            __nv_bfloat16 init_c = __nv_bfloat16::from_float(0.05f * std::sin(0.05f * float(i)));
            d_cs_seq[i] = init_c;
            d_cs_bat[i] = init_c;
        }
        for (int i = 0; i < conv_ch; ++i) d_cb[i] = __nv_bfloat16::from_float(0.01f);
        for (int h = 0; h < nh; ++h) {
            d_alog[h] = __nv_bfloat16::from_float(-1.5f);
            d_D[h]    = __nv_bfloat16::from_float(0.2f);
            d_dt[h]   = __nv_bfloat16::from_float(-2.0f);
        }
        for (int i = 0; i < inter; ++i) d_nw[i] = __nv_bfloat16::from_float(1.0f);
        for (int i = 0; i < inter * 128; ++i) d_ssm_seq[i] = d_ssm_bat[i] = 0.02f * std::cos(0.03f * float(i));

        for (int m = 0; m < M; ++m) {
            mamba2_nemotron_step_cuda(
                d_out_seq + m * inter, d_in + m * in_stride, d_cw, d_cb, d_cs_seq,
                d_alog, d_D, d_dt, d_nw, d_ssm_seq, nullptr, nullptr, 1e-5f, 0, nh, hd);
            if (m == 0) {
                cudaDeviceSynchronize();
                std::memcpy(d_cs_ref0, d_cs_seq, conv_ch * 4 * sizeof(__nv_bfloat16));
                std::memcpy(d_ssm_ref0, d_ssm_seq, inter * 128 * sizeof(float));
            }
        }
        mamba2_nemotron_step_batch_cuda(
            d_out_bat, d_in, d_cw, d_cb, d_cs_bat,
            d_alog, d_D, d_dt, d_nw, d_ssm_bat, nullptr, nullptr,
            M, 1e-5f, 0, nh, hd,
            d_cs_s0, d_ssm_s0, d_cs_s1, d_ssm_s1, d_cs_s2, d_ssm_s2);
        cudaDeviceSynchronize();

        float out_diff = 0.0f, s0_diff = 0.0f, final_ssm_diff = 0.0f;
        for (int i = 0; i < M * inter; ++i) out_diff = std::max(out_diff, std::fabs(d_out_seq[i].to_float() - d_out_bat[i].to_float()));
        for (int i = 0; i < inter * 128; ++i) {
            s0_diff = std::max(s0_diff, std::fabs(d_ssm_ref0[i] - d_ssm_s0[i]));
            final_ssm_diff = std::max(final_ssm_diff, std::fabs(d_ssm_seq[i] - d_ssm_bat[i]));
        }
        std::cout << "       Mamba-2 Seq vs Batch out_diff=" << out_diff
                  << " slot0_ssm_diff=" << s0_diff << " final_ssm_diff=" << final_ssm_diff << std::endl;
        TEST_CHECK(out_diff < 1e-3f && s0_diff < 1e-5f && final_ssm_diff < 1e-5f, "Mamba-2 batch / slot mismatch");

        cudaFree(d_in); cudaFree(d_cw); cudaFree(d_cb); cudaFree(d_alog); cudaFree(d_D); cudaFree(d_dt); cudaFree(d_nw);
        cudaFree(d_cs_seq); cudaFree(d_cs_bat); cudaFree(d_cs_s0); cudaFree(d_cs_s1); cudaFree(d_cs_s2); cudaFree(d_cs_ref0);
        cudaFree(d_ssm_seq); cudaFree(d_ssm_bat); cudaFree(d_ssm_s0); cudaFree(d_ssm_s1); cudaFree(d_ssm_s2); cudaFree(d_ssm_ref0);
        cudaFree(d_out_seq); cudaFree(d_out_bat);
    }

    std::cout << "       PASS: Nemotron-3.5 / Bolt Native Metal Kernels" << std::endl;
    return true;
}

bool test_deepseek_v41_kernels() {
    std::cout << "[TEST] 15. DeepSeek-V4.1-Flash Native Metal Kernels..." << std::endl;

    // 15a. Stream-ordered BF16 cublasGemmEx (CUBLAS_OP_T, CUBLAS_OP_N)
    {
        const int M = 4, N = 24, K = 64;
        __nv_bfloat16 *d_A = nullptr, *d_W = nullptr, *d_C = nullptr;
        cudaMalloc((void**)&d_A, M * K * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_W, N * K * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_C, M * N * sizeof(__nv_bfloat16));
        for (int i = 0; i < M * K; ++i) d_A[i] = __nv_bfloat16::from_float(0.2f * std::sin(0.11f * float(i)));
        for (int i = 0; i < N * K; ++i) d_W[i] = __nv_bfloat16::from_float(0.2f * std::cos(0.13f * float(i)));
        for (int i = 0; i < M * N; ++i) d_C[i] = __nv_bfloat16::from_float(0.5f);

        cublasHandle_t handle = nullptr;
        cublasCreate(&handle);
        cudaStream_t st = nullptr;
        cudaStreamCreate(&st);
        cublasSetStream(handle, st);
        float alpha = 1.0f, beta = 0.5f;
        // Row-major C[M, N] = alpha * A[M, K] * W[N, K]^T + beta * C[M, N]
        // Col-major: C_col(N, M) = alpha * W_col(K, N)^T * A_col(K, M) + beta * C_col(N, M)
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                     &alpha, d_W, CUDA_R_16BF, K, d_A, CUDA_R_16BF, K,
                     &beta, d_C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        cudaStreamSynchronize(st);

        float max_err = 0.0f;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float ref = 0.5f * 0.5f;
                for (int k = 0; k < K; ++k) ref += d_A[m * K + k].to_float() * d_W[n * K + k].to_float();
                max_err = std::max(max_err, std::fabs(d_C[m * N + n].to_float() - ref));
            }
        }
        std::cout << "       Stream BF16 cublasGemmEx max_err=" << max_err << std::endl;
        TEST_CHECK(max_err < 0.03f, "BF16 cublasGemmEx mismatch");

        // Test Apple M6 MPP matmul2d BF16 cublasGemmEx (M=19 >= 8, N=72 >= 8) + FP8 E8M0 MPP & 8-token tiles!
        {
            const int M2 = 19, N2 = 72, K2 = 64;
            __nv_bfloat16 *dA2 = nullptr, *dW2 = nullptr, *dC2 = nullptr;
            cudaMalloc((void**)&dA2, M2 * K2 * sizeof(__nv_bfloat16));
            cudaMalloc((void**)&dW2, N2 * K2 * sizeof(__nv_bfloat16));
            cudaMalloc((void**)&dC2, M2 * N2 * sizeof(__nv_bfloat16));
            for (int i = 0; i < M2 * K2; ++i) dA2[i] = __nv_bfloat16::from_float(0.2f * std::sin(0.09f * float(i)));
            for (int i = 0; i < N2 * K2; ++i) dW2[i] = __nv_bfloat16::from_float(0.2f * std::cos(0.11f * float(i)));
            for (int i = 0; i < M2 * N2; ++i) dC2[i] = __nv_bfloat16::from_float(0.5f);

            cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N2, M2, K2,
                         &alpha, dW2, CUDA_R_16BF, K2, dA2, CUDA_R_16BF, K2,
                         &beta, dC2, CUDA_R_16BF, N2, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            cudaStreamSynchronize(st);

            float mpp_cb_err = 0.0f;
            for (int m = 0; m < M2; ++m) {
                for (int n = 0; n < N2; ++n) {
                    float ref = 0.5f * 0.5f;
                    for (int k = 0; k < K2; ++k) ref += dA2[m * K2 + k].to_float() * dW2[n * K2 + k].to_float();
                    mpp_cb_err = std::max(mpp_cb_err, std::fabs(dC2[m * N2 + n].to_float() - ref));
                }
            }
            std::cout << "       MPP BF16 cublasGemmEx (M=19,N=72,K=64) max_err=" << mpp_cb_err << std::endl;
            TEST_CHECK(mpp_cb_err < 0.04f, "MPP BF16 cublasGemmEx mismatch");

            // FP8 E8M0 MPP (groups=1, M=19, N=72, K=64, block_size=32) vs sequential M=1
            uint8_t *d_fp8_w = nullptr, *d_fp8_s = nullptr;
            __nv_bfloat16 *d_fp8_mpp = nullptr, *d_fp8_ref = nullptr;
            cudaMalloc((void**)&d_fp8_w, N2 * K2);
            cudaMalloc((void**)&d_fp8_s, ((N2 + 31) / 32) * ((K2 + 31) / 32));
            cudaMalloc((void**)&d_fp8_mpp, M2 * N2 * sizeof(__nv_bfloat16));
            cudaMalloc((void**)&d_fp8_ref, M2 * N2 * sizeof(__nv_bfloat16));
            const uint8_t fp8_test_bytes[4] = {0x30, 0x34, 0x38, 0xB4};
            for (int i = 0; i < N2 * K2; ++i) d_fp8_w[i] = fp8_test_bytes[(i * 7 + 3) & 3];
            for (int i = 0; i < ((N2 + 31) / 32) * ((K2 + 31) / 32); ++i) d_fp8_s[i] = 126; // 2^-1 = 0.5
            gemv_fp8_grouped_batch_cuda(d_fp8_mpp, dA2, d_fp8_w, d_fp8_s, M2, N2, K2, 1, 32, 0);
            for (int m = 0; m < M2; ++m) {
                gemv_fp8_cuda(d_fp8_ref + m * N2, dA2 + m * K2, d_fp8_w, d_fp8_s, N2, K2, 32, 0);
            }
            cudaDeviceSynchronize();
            float fp8_mpp_diff = 0.0f;
            for (int i = 0; i < M2 * N2; ++i) fp8_mpp_diff = std::max(fp8_mpp_diff, std::fabs(d_fp8_mpp[i].to_float() - d_fp8_ref[i].to_float()));
            std::cout << "       FP8 E8M0 MPP (M=19,N=72,K=64) vs M=1 max_diff=" << fp8_mpp_diff << std::endl;
            TEST_CHECK(fp8_mpp_diff < 0.04f, "FP8 E8M0 MPP mismatch");

            cudaFree(d_fp8_w); cudaFree(d_fp8_s); cudaFree(d_fp8_mpp); cudaFree(d_fp8_ref);
            cudaFree(dA2); cudaFree(dW2); cudaFree(dC2);
        }

        cublasDestroy(handle);
        cudaStreamDestroy(st);
        cudaFree(d_A); cudaFree(d_W); cudaFree(d_C);
    }

    // 15b. Hyper-Connections Sinkhorn, Pre/Post Update, Head Reduce & Engram Gated Residual
    {
        const int M = 2, hc = 4, dim = 64, mix_sz = (2 + hc) * hc;
        __nv_bfloat16 *d_hc = nullptr, *d_res = nullptr, *d_norm_w = nullptr, *d_hid = nullptr, *d_kv = nullptr, *d_qw = nullptr, *d_kw = nullptr;
        float *d_fn = nullptr, *d_mix = nullptr, *d_scale = nullptr, *d_base = nullptr, *d_pre = nullptr, *d_post = nullptr, *d_comb = nullptr;
        cudaMalloc((void**)&d_hc, M * hc * dim * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_res, M * hc * dim * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_norm_w, dim * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_hid, M * dim * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_kv, M * (hc + 1) * dim * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_qw, hc * dim * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_kw, hc * dim * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_fn, mix_sz * (hc * dim) * sizeof(float));
        cudaMalloc((void**)&d_mix, M * mix_sz * sizeof(float));
        cudaMalloc((void**)&d_scale, 3 * sizeof(float));
        cudaMalloc((void**)&d_base, mix_sz * sizeof(float));
        cudaMalloc((void**)&d_pre, M * hc * sizeof(float));
        cudaMalloc((void**)&d_post, M * hc * sizeof(float));
        cudaMalloc((void**)&d_comb, M * hc * hc * sizeof(float));

        for (int i = 0; i < M * hc * dim; ++i) d_hc[i] = d_res[i] = __nv_bfloat16::from_float(0.3f * std::sin(0.1f * float(i + 1)));
        for (int i = 0; i < dim; ++i) d_norm_w[i] = __nv_bfloat16::from_float(1.0f);
        for (int i = 0; i < mix_sz * hc * dim; ++i) d_fn[i] = 0.02f * std::cos(0.07f * float(i));
        d_scale[0] = 0.5f; d_scale[1] = 0.5f; d_scale[2] = 0.5f;
        for (int i = 0; i < mix_sz; ++i) d_base[i] = 0.05f * float((i % 5) - 2);
        for (int i = 0; i < M * (hc + 1) * dim; ++i) d_kv[i] = __nv_bfloat16::from_float(0.2f * std::cos(0.13f * float(i)));
        for (int i = 0; i < hc * dim; ++i) d_qw[i] = d_kw[i] = __nv_bfloat16::from_float(1.0f);

        engram_gated_residual_cuda(d_hc, d_kv, d_qw, d_kw, M, hc, dim, 1e-6f, 0);
        gemv_hc_pre_norm_batch_cuda(d_mix, d_hc, d_fn, M, mix_sz, hc * dim, 1e-6f, 0);
        hc_split_sinkhorn_batch_cuda(d_pre, d_post, d_comb, d_mix, d_scale, d_base, M, hc, 12, 1e-6f, 0);
        hc_pre_weighted_add_norm_batch_cuda(d_hid, d_hc, d_pre, d_norm_w, M, dim, hc, 1e-6f, 0);
        hc_post_update_batch_cuda(d_hc, d_hid, d_res, d_post, d_comb, M, dim, hc, 0);
        hc_head_reduce_cuda(d_hid, d_hc, d_mix, d_scale, d_base, dim, hc, 0);
        cudaDeviceSynchronize();

        // Check Sinkhorn doubly-stochastic rows & cols sum to ~1.0
        for (int r = 0; r < hc; ++r) {
            float rsum = 0.0f, csum = 0.0f;
            for (int c = 0; c < hc; ++c) {
                rsum += d_comb[r * hc + c];
                csum += d_comb[c * hc + r];
            }
            TEST_CHECK(std::fabs(rsum - 1.0f) < 0.01f && std::fabs(csum - 1.0f) < 0.01f, "Sinkhorn matrix not doubly stochastic");
        }
        float head_energy = 0.0f;
        for (int i = 0; i < dim; ++i) {
            float v = d_hid[i].to_float();
            TEST_CHECK(std::isfinite(v), "hc_head_reduce produced non-finite value");
            head_energy += v * v;
        }
        std::cout << "       DeepSeek-V4.1 HC Sinkhorn + Engram + HeadReduce energy=" << head_energy << std::endl;
        TEST_CHECK(head_energy > 1e-4f, "hc_head_reduce output unexpectedly zero");

        cudaFree(d_hc); cudaFree(d_res); cudaFree(d_norm_w); cudaFree(d_hid); cudaFree(d_kv); cudaFree(d_qw); cudaFree(d_kw);
        cudaFree(d_fn); cudaFree(d_mix); cudaFree(d_scale); cudaFree(d_base); cudaFree(d_pre); cudaFree(d_post); cudaFree(d_comb);
    }

    // 15c. DeepSeek-V4.1 SqrtSoftplus Gating + Mixed Hot (MXFP4) / Cold (IQ2_XXS + Q2_K) Grouped MoE
    {
        const int M = 2, n_experts = 8, top_k = 6, K = 256, N = 256;
        __nv_bfloat16* d_scores = nullptr; cudaMalloc((void**)&d_scores, M * n_experts * sizeof(__nv_bfloat16));
        int32_t* d_topk_ids = nullptr;     cudaMalloc((void**)&d_topk_ids, M * top_k * sizeof(int32_t));
        float* d_topk_w = nullptr;         cudaMalloc((void**)&d_topk_w, M * top_k * sizeof(float));
        uint8_t* d_type_map = nullptr;     cudaMalloc((void**)&d_type_map, n_experts);
        for (int i = 0; i < M * n_experts; ++i) d_scores[i] = __nv_bfloat16::from_float(0.5f * std::cos(float(i * 5 + 1)));
        for (int e = 0; e < n_experts; ++e) d_type_map[e] = (e < 4) ? 1 : 0; // 0..3 Hot MXFP4, 4..7 Cold IQ2_XXS+Q2_K

        deepseek_v41_gating_top6_batch_cuda(d_topk_ids, d_topk_w, d_scores, nullptr, M, n_experts, top_k, 2.5f, 0.7f, 0);

        // Hot blob: w1_w(N*K/2) + w1_s(N*K/32) + w3_w(N*K/2) + w3_s(N*K/32) + w2_w(K*N/2) + w2_s(K*N/32)
        const size_t hot_w1_w = (size_t)N * (K / 2), hot_w1_s = (size_t)N * (K / 32);
        const size_t hot_w3_off = hot_w1_w + hot_w1_s;
        const size_t hot_w2_w_off = 2ULL * (size_t)N * (size_t)(K / 2 + K / 32);
        const size_t hot_w2_s_off = hot_w2_w_off + (size_t)K * (N / 2);
        const size_t hot_blob_sz = hot_w2_s_off + (size_t)K * (N / 32);

        // Cold blob: w1(N * 1 * 66) + w3(N * 1 * 66) + w2(K * 1 * 84)
        const int w1_cold_off = 0;
        const int w3_cold_off = N * (K / 256) * 66;
        const int w2_cold_off = 2 * w3_cold_off;
        const size_t cold_blob_sz = (size_t)w2_cold_off + (size_t)K * (N / 256) * 84ULL;

        uint8_t* exp_bufs[8];
        const void** d_flat_ptrs = nullptr; cudaMalloc((void**)&d_flat_ptrs, n_experts * sizeof(void*));
        for (int e = 0; e < n_experts; ++e) {
            if (e < 4) {
                cudaMalloc((void**)&exp_bufs[e], hot_blob_sz);
                for (size_t b = 0; b < hot_blob_sz; ++b) exp_bufs[e][b] = uint8_t((e * 29 + b * 17) & 0x77);
                // Set E8M0 scales to 125 (2^-2 = 0.25)
                std::memset(exp_bufs[e] + hot_w1_w, 125, hot_w1_s);
                std::memset(exp_bufs[e] + hot_w3_off + hot_w1_w, 125, hot_w1_s);
                std::memset(exp_bufs[e] + hot_w2_s_off, 125, (size_t)K * (N / 32));
            } else {
                cudaMalloc((void**)&exp_bufs[e], cold_blob_sz);
                for (size_t b = 0; b < cold_blob_sz; ++b) exp_bufs[e][b] = uint8_t((e * 37 + b * 11) & 0x3F);
                for (int off = 0; off < w2_cold_off; off += 66) *(uint16_t*)(exp_bufs[e] + off) = 0x2C00;
                for (size_t off = (size_t)w2_cold_off; off < cold_blob_sz; off += 84) {
                    *(uint16_t*)(exp_bufs[e] + off + 80) = 0x2C00; // d
                    *(uint16_t*)(exp_bufs[e] + off + 82) = 0x2400; // dmin
                }
            }
            d_flat_ptrs[e] = exp_bufs[e];
        }

        __nv_bfloat16 *d_vec = nullptr, *d_gate = nullptr, *d_down = nullptr, *d_accum = nullptr;
        __nv_bfloat16 *d_ref_gate = nullptr, *d_ref_down = nullptr;
        cudaMalloc((void**)&d_vec, M * K * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_gate, M * top_k * N * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_down, M * top_k * K * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_accum, M * K * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_ref_gate, N * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_ref_down, K * sizeof(__nv_bfloat16));
        for (int i = 0; i < M * K; ++i) d_vec[i] = __nv_bfloat16::from_float(0.25f * std::sin(0.05f * float(i + 1)));

        gemv_mixed_moe_swiglu_fused_batch_cuda(d_gate, d_vec, w1_cold_off, w3_cold_off, N, K, 0.0f, d_topk_ids, d_flat_ptrs, d_type_map, 0, n_experts, M, 0);
        gemv_mixed_moe_down_batch_cuda(d_down, d_gate, d_topk_ids, d_flat_ptrs, d_type_map, 0, n_experts, w2_cold_off, K, N, M, 0);
        fused_moe_accum_dynamic_batch_cuda(d_accum, d_down, d_topk_w, nullptr, K, M, 0);
        cudaDeviceSynchronize();

        // Cross-check every single (m, k) slot against standalone FP4 or IQ2_XXS/Q2_K kernels!
        float max_mixed_diff = 0.0f;
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < top_k; ++k) {
                int eid = d_topk_ids[m * top_k + k];
                if (eid < 4) {
                    gemv_fp4_swiglu_fused_cuda(
                        d_ref_gate, d_vec + m * K,
                        exp_bufs[eid], exp_bufs[eid] + hot_w1_w,
                        exp_bufs[eid] + hot_w3_off, exp_bufs[eid] + hot_w3_off + hot_w1_w,
                        N, K, 0.0f, 0);
                    gemv_fp4_cuda(
                        d_ref_down, d_ref_gate,
                        exp_bufs[eid] + hot_w2_w_off, exp_bufs[eid] + hot_w2_s_off,
                        K, N, 0);
                } else {
                    gemv_iq2_xxs_swiglu_fused_cuda(
                        d_ref_gate, d_vec + m * K,
                        (const block_iq2_xxs*)(exp_bufs[eid] + w1_cold_off),
                        (const block_iq2_xxs*)(exp_bufs[eid] + w3_cold_off),
                        N, K, 0.0f, 0);
                    gemv_q2_k_cuda(
                        d_ref_down, d_ref_gate,
                        (const block_q2_K*)(exp_bufs[eid] + w2_cold_off),
                        K, N, 0);
                }
                cudaDeviceSynchronize();
                for (int c = 0; c < K; ++c) {
                    float got = d_down[(m * top_k + k) * K + c].to_float();
                    float ref = d_ref_down[c].to_float();
                    max_mixed_diff = std::max(max_mixed_diff, std::fabs(got - ref));
                }
            }
        }
        std::cout << "       DeepSeek-V4.1 Mixed Hot(MXFP4)/Cold(IQ2_XXS+Q2_K) MoE max_diff=" << max_mixed_diff << std::endl;
        TEST_CHECK(max_mixed_diff == 0.0f, "Mixed Hot/Cold Grouped MoE differed from standalone kernels");

        for (int e = 0; e < n_experts; ++e) cudaFree(exp_bufs[e]);
        cudaFree(d_flat_ptrs); cudaFree(d_scores); cudaFree(d_topk_ids); cudaFree(d_topk_w); cudaFree(d_type_map);
        cudaFree(d_vec); cudaFree(d_gate); cudaFree(d_down); cudaFree(d_accum); cudaFree(d_ref_gate); cudaFree(d_ref_down);
    }

    // 15d. YaRN precompute_freqs + KV Compressor + IEEE-754 Top-K Indexer + Online-Softmax Dual-Cache MLA
    {
        const int max_seq = 32, hd = 128, rdim = 64, ratio = 4, n_heads = 64;
        float *d_freqs = nullptr, *d_freqs_yarn = nullptr;
        cudaMalloc((void**)&d_freqs, max_seq * rdim * sizeof(float));
        cudaMalloc((void**)&d_freqs_yarn, max_seq * rdim * sizeof(float));
        precompute_freqs_cuda(d_freqs, max_seq, rdim, 10000.0f, 1.0f, 0, 32, 1, 0);
        precompute_freqs_cuda(d_freqs_yarn, max_seq, rdim, 10000.0f, 8.0f, 4096, 32, 1, 0);
        cudaDeviceSynchronize();
        float yarn_diff = 0.0f;
        for (int i = 0; i < max_seq * rdim; ++i) yarn_diff = std::max(yarn_diff, std::fabs(d_freqs[i] - d_freqs_yarn[i]));
        TEST_CHECK(yarn_diff > 0.01f, "YaRN precompute_freqs_cuda ignored scaling factor");

        // KV Compressor batch step over M=4 (pos = 0,1,2,3 -> emits 1 compressed entry!)
        const int M_comp = 4, proj_dim = 2 * hd, max_comp = 24;
        int32_t *d_pos = nullptr, *d_comp_cnt = nullptr;
        float *d_pkv = nullptr, *d_pgate = nullptr, *d_kv_st = nullptr, *d_sc_st = nullptr, *d_ape = nullptr;
        __nv_bfloat16 *d_cnorm = nullptr, *d_comp_cache = nullptr, *d_idx_wk = nullptr, *d_idx_norm = nullptr, *d_idx_cache = nullptr;
        cudaMalloc((void**)&d_pos, M_comp * sizeof(int32_t));
        cudaMalloc((void**)&d_comp_cnt, M_comp * sizeof(int32_t));
        cudaMalloc((void**)&d_pkv, M_comp * proj_dim * sizeof(float));
        cudaMalloc((void**)&d_pgate, M_comp * proj_dim * sizeof(float));
        cudaMalloc((void**)&d_kv_st, 2 * ratio * proj_dim * sizeof(float));
        cudaMalloc((void**)&d_sc_st, 2 * ratio * proj_dim * sizeof(float));
        cudaMalloc((void**)&d_ape, ratio * proj_dim * sizeof(float));
        cudaMalloc((void**)&d_cnorm, hd * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_comp_cache, max_comp * hd * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_idx_wk, 128 * hd * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_idx_norm, 128 * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_idx_cache, max_comp * 128 * sizeof(__nv_bfloat16));

        for (int m = 0; m < M_comp; ++m) { d_pos[m] = m; d_comp_cnt[m] = 0; }
        cudaMemset(d_kv_st, 0, 2 * ratio * proj_dim * sizeof(float));
        cudaMemset(d_sc_st, 0, 2 * ratio * proj_dim * sizeof(float));
        for (int i = 0; i < M_comp * proj_dim; ++i) {
            d_pkv[i]   = 0.3f * std::sin(0.09f * float(i + 1));
            d_pgate[i] = 0.2f * std::cos(0.07f * float(i));
        }
        for (int i = 0; i < ratio * proj_dim; ++i) d_ape[i] = 0.05f;
        for (int i = 0; i < hd; ++i) d_cnorm[i] = __nv_bfloat16::from_float(1.0f);
        for (int i = 0; i < 128 * hd; ++i) d_idx_wk[i] = __nv_bfloat16::from_float(0.05f * std::cos(0.11f * float(i)));
        for (int i = 0; i < 128; ++i) d_idx_norm[i] = __nv_bfloat16::from_float(1.0f);

        compressor_device_batch_step_cuda(
            d_pos, d_comp_cnt, d_pkv, d_pgate, M_comp,
            d_kv_st, d_sc_st, d_ape, d_cnorm, d_comp_cache, d_freqs_yarn,
            ratio, hd, rdim, 1e-6f, max_comp, 0, d_idx_wk, d_idx_norm, d_idx_cache);
        cudaDeviceSynchronize();

        TEST_CHECK(d_comp_cnt[0] == 1, "KV Compressor did not emit 1 compressed entry after 4 steps");
        float comp_e = 0.0f, idx_e = 0.0f;
        for (int i = 0; i < hd; ++i) comp_e += d_comp_cache[i].to_float() * d_comp_cache[i].to_float();
        for (int i = 0; i < 128; ++i) idx_e += d_idx_cache[i].to_float() * d_idx_cache[i].to_float();
        TEST_CHECK(comp_e > 1e-3f && idx_e > 1e-3f, "Compressed KV or Indexer KV cache empty");

        // Indexer Top-K exact tie-breaking selection (20 entries -> top 7)
        d_comp_cnt[0] = 20;
        for (int c = 1; c < 20; ++c) {
            for (int d = 0; d < 128; ++d) {
                // Make several entries tie so 1-ULP tie-breaker is exercised!
                int bucket = c / 3;
                d_idx_cache[c * 128 + d] = __nv_bfloat16::from_float(0.1f * float(bucket + 1) * std::sin(0.05f * float(d + 1)));
            }
        }
        __nv_bfloat16* d_idx_q = nullptr; cudaMalloc((void**)&d_idx_q, n_heads * 128 * sizeof(__nv_bfloat16));
        float* d_idx_w = nullptr;         cudaMalloc((void**)&d_idx_w, n_heads * sizeof(float));
        float* d_idx_sc = nullptr;        cudaMalloc((void**)&d_idx_sc, max_comp * sizeof(float));
        uint8_t* d_idx_mask = nullptr;    cudaMalloc((void**)&d_idx_mask, max_comp);
        for (int i = 0; i < n_heads * 128; ++i) d_idx_q[i] = __nv_bfloat16::from_float(0.2f * std::sin(0.05f * float((i % 128) + 1)));
        for (int h = 0; h < n_heads; ++h) d_idx_w[h] = 1.0f;

        indexer_score_and_mask_cuda(d_idx_mask, d_idx_sc, d_idx_cache, d_idx_q, d_idx_w, d_comp_cnt, max_comp, 7, 0, n_heads);
        cudaDeviceSynchronize();
        int mask_ones = 0;
        for (int c = 0; c < 20; ++c) mask_ones += (d_idx_mask[c] != 0) ? 1 : 0;
        std::cout << "       DeepSeek-V4.1 Indexer Top-7 of 20 selected=" << mask_ones << std::endl;
        TEST_CHECK(mask_ones == 7, "Indexer Top-K mask count != 7");

        // Online-Softmax Dual-Cache Fused MLA (M = 2, 64 heads, sliding window + compressed KV + sink)
        const int M_mla = 2, win = 8;
        __nv_bfloat16 *d_mla_q = nullptr, *d_raw_kv = nullptr, *d_bat_kv = nullptr, *d_mla_out = nullptr;
        float* d_sink = nullptr;
        cudaMalloc((void**)&d_mla_q, M_mla * n_heads * hd * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_raw_kv, win * hd * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_bat_kv, M_mla * hd * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_mla_out, M_mla * n_heads * hd * sizeof(__nv_bfloat16));
        cudaMalloc((void**)&d_sink, n_heads * sizeof(float));

        for (int i = 0; i < M_mla * n_heads * hd; ++i) d_mla_q[i] = __nv_bfloat16::from_float(0.2f * std::cos(0.09f * float(i)));
        for (int i = 0; i < win * hd; ++i) d_raw_kv[i] = __nv_bfloat16::from_float(0.2f * std::sin(0.11f * float(i + 1)));
        for (int i = 0; i < M_mla * hd; ++i) d_bat_kv[i] = __nv_bfloat16::from_float(0.25f * std::cos(0.07f * float(i + 3)));
        for (int h = 0; h < n_heads; ++h) d_sink[h] = -2.0f;
        d_pos[0] = 4; d_pos[1] = 5;
        d_comp_cnt[0] = 1; d_comp_cnt[1] = 1;

        mla_attention_fused_batch_cuda(
            d_mla_q, d_raw_kv, d_bat_kv, d_comp_cache, d_sink, d_mla_out,
            d_pos, d_comp_cnt, M_mla, d_freqs, 64, hd, rdim,
            1.0f / std::sqrt(float(hd)), 1e-6f, win, 0, nullptr, 0);
        cudaDeviceSynchronize();

        float mla_e = 0.0f;
        for (int i = 0; i < M_mla * n_heads * hd; ++i) {
            float v = d_mla_out[i].to_float();
            TEST_CHECK(std::isfinite(v), "Dual-Cache MLA output is NaN/Inf");
            mla_e += v * v;
        }
        std::cout << "       DeepSeek-V4.1 Dual-Cache Online-Softmax MLA norm=" << std::sqrt(mla_e) << std::endl;
        TEST_CHECK(mla_e > 0.1f, "Dual-Cache MLA output unexpectedly zero");

        cudaFree(d_freqs); cudaFree(d_freqs_yarn);
        cudaFree(d_pos); cudaFree(d_comp_cnt); cudaFree(d_pkv); cudaFree(d_pgate); cudaFree(d_kv_st); cudaFree(d_sc_st); cudaFree(d_ape);
        cudaFree(d_cnorm); cudaFree(d_comp_cache); cudaFree(d_idx_wk); cudaFree(d_idx_norm); cudaFree(d_idx_cache);
        cudaFree(d_idx_q); cudaFree(d_idx_w); cudaFree(d_idx_sc); cudaFree(d_idx_mask);
        cudaFree(d_mla_q); cudaFree(d_raw_kv); cudaFree(d_bat_kv); cudaFree(d_mla_out); cudaFree(d_sink);
    }

    std::cout << "       PASS: DeepSeek-V4.1-Flash Native Metal Kernels" << std::endl;
    return true;
}

static void fill_q4_0_matrix_test(uint8_t* dst, int rows, int cols, float scale_f) {
    uint16_t d_f16 = 0x2E66u; // ~0.1f in FP16
    (void)scale_f;
    const int n_blks = cols / 32;
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = dst + (size_t)r * n_blks * 18;
        for (int b = 0; b < n_blks; ++b) {
            uint8_t* blk = row + b * 18;
            std::memcpy(blk, &d_f16, 2);
            for (int j = 0; j < 16; ++j) {
                uint8_t lo = uint8_t(((r + b + j) % 15) + 1);
                uint8_t hi = uint8_t(((r * 3 + b + j + 5) % 15) + 1);
                blk[2 + j] = uint8_t(lo | (hi << 4));
            }
        }
    }
}

bool test_qwen4_exp_kernels() {
    std::cout << "[TEST] 16. Qwen4-Exp (Qwen3.8-Flash-Next) & DFlash2 Native Metal Kernels..." << std::endl;

    constexpr int N_EMBD = 2560;
    constexpr int N_STREAMS = 4;
    constexpr int STREAM_TOT = 10240;
    constexpr int HC_RANK = 320;
    const float eps = 1e-6f;

    // 16a. 4-Stream Hyper-Connection GR Read (BF16 & Q8_0) + Precomputed Inject Gates + Fused Prev-Write
    {
        const int M = 3;
        float *d_R1 = nullptr, *d_R2 = nullptr, *d_nw = nullptr, *d_x1 = nullptr, *d_x2 = nullptr, *d_tmp = nullptr, *d_sub = nullptr;
        uint16_t *d_down = nullptr, *d_up = nullptr, *d_inj = nullptr;
        void *d_q8_1 = nullptr, *d_q8_2 = nullptr;

        cudaMalloc((void**)&d_R1, (M * STREAM_TOT + M * N_STREAMS) * sizeof(float));
        cudaMalloc((void**)&d_R2, (M * STREAM_TOT + M * N_STREAMS) * sizeof(float));
        cudaMalloc((void**)&d_nw, STREAM_TOT * sizeof(float));
        cudaMalloc((void**)&d_down, (size_t)HC_RANK * STREAM_TOT * sizeof(uint16_t));
        cudaMalloc((void**)&d_up,   (size_t)STREAM_TOT * HC_RANK * sizeof(uint16_t));
        cudaMalloc((void**)&d_inj,  (size_t)N_STREAMS * STREAM_TOT * sizeof(uint16_t));
        cudaMalloc((void**)&d_x1,   M * N_EMBD * sizeof(float));
        cudaMalloc((void**)&d_x2,   M * N_EMBD * sizeof(float));
        cudaMalloc((void**)&d_sub,  M * N_EMBD * sizeof(float));
        cudaMalloc((void**)&d_tmp,  (M * (STREAM_TOT + HC_RANK) + 16384) * sizeof(float));
        cudaMalloc(&d_q8_1, M * qwen4_q8_1_bytes(N_EMBD));
        cudaMalloc(&d_q8_2, M * qwen4_q8_1_bytes(N_EMBD));

        for (int i = 0; i < M * STREAM_TOT; ++i) {
            float v = 0.2f * std::sin(0.013f * float(i + 1));
            d_R1[i] = v; d_R2[i] = v;
        }
        for (int i = 0; i < STREAM_TOT; ++i) d_nw[i] = 0.9f + 0.1f * std::cos(0.01f * float(i));
        for (size_t i = 0; i < (size_t)HC_RANK * STREAM_TOT; ++i) {
            uint16_t b = __nv_bfloat16::from_float(0.02f * std::sin(0.017f * float(i % 997))).__x;
            d_down[i] = b; d_up[i] = b;
        }
        for (int i = 0; i < N_STREAMS * STREAM_TOT; ++i)
            d_inj[i] = __nv_bfloat16::from_float(0.03f * std::cos(0.019f * float(i % 509))).__x;
        for (int i = 0; i < M * N_EMBD; ++i) d_sub[i] = 0.15f * std::cos(0.023f * float(i));

        // Compare M=3 batch GR read+write vs 3x M=1 sequential GR read+write
        qwen4_gr_read_batchM_cuda(d_R1, d_nw, d_down, d_up, d_x1, M, d_tmp, eps, 0, d_inj, d_q8_1);
        qwen4_gr_write_batchM_cuda(d_R1, d_sub, M, 0);

        for (int m = 0; m < M; ++m) {
            // Copy each token's R into a compact [10240 + 4] slot to test M=1 precomputed gates at R + 10240
            float* r_slot = d_tmp + M * (STREAM_TOT + HC_RANK);
            cudaMemcpy(r_slot, d_R2 + m * STREAM_TOT, STREAM_TOT * sizeof(float), cudaMemcpyDeviceToDevice);
            qwen4_gr_read_cuda(r_slot, d_nw, d_down, d_up, d_x2 + m * N_EMBD, d_tmp, eps, 0, d_inj, (uint8_t*)d_q8_2 + m * qwen4_q8_1_bytes(N_EMBD));
            qwen4_gr_write_cuda(r_slot, d_nw, d_inj, d_sub + m * N_EMBD, d_tmp, eps, 0, false);
            cudaMemcpy(d_R2 + m * STREAM_TOT, r_slot, STREAM_TOT * sizeof(float), cudaMemcpyDeviceToDevice);
        }
        cudaDeviceSynchronize();

        float max_xdiff = 0.0f, max_rdiff = 0.0f;
        for (int i = 0; i < M * N_EMBD; ++i) max_xdiff = std::max(max_xdiff, std::fabs(d_x1[i] - d_x2[i]));
        for (int i = 0; i < M * STREAM_TOT; ++i) max_rdiff = std::max(max_rdiff, std::fabs(d_R1[i] - d_R2[i]));
        std::cout << "       Qwen4-Exp GR Read/Write Batch vs Seq x_diff=" << max_xdiff << " R_diff=" << max_rdiff << std::endl;
        TEST_CHECK(max_xdiff < 1e-4f && max_rdiff < 1e-4f, "Qwen4-Exp GR Read/Write mismatch");

        cudaFree(d_R1); cudaFree(d_R2); cudaFree(d_nw); cudaFree(d_down); cudaFree(d_up); cudaFree(d_inj);
        cudaFree(d_x1); cudaFree(d_x2); cudaFree(d_sub); cudaFree(d_tmp); cudaFree(d_q8_1); cudaFree(d_q8_2);
    }

    // 16b. GDN Prefill M=4 + Speculative State Rollback to commit_len=2 vs Sequential 2-Step Decode
    {
        const int M = 4, K_COMMIT = 2;
        float *d_x = nullptr, *d_conv_seq = nullptr, *d_conv_spec = nullptr, *d_ssm_seq = nullptr, *d_ssm_spec = nullptr;
        float *d_y_seq = nullptr, *d_y_spec = nullptr, *d_scratch = nullptr;
        float *d_wconv = nullptr, *d_ssma = nullptr, *d_dtbias = nullptr, *d_ssmnorm = nullptr;
        uint16_t *d_wa = nullptr, *d_wb = nullptr;
        uint8_t *d_wqkv = nullptr, *d_wgate = nullptr, *d_wout = nullptr;
        void *d_xq8 = nullptr, *d_q8_sc = nullptr;

        cudaMalloc((void**)&d_x, M * N_EMBD * sizeof(float));
        cudaMalloc(&d_xq8, M * qwen4_q8_1_bytes(N_EMBD));
        cudaMalloc((void**)&d_wqkv,  10240 * qwen4_ggml_row_bytes(QWEN4_GGML_TYPE_Q4_0, N_EMBD));
        cudaMalloc((void**)&d_wgate, 6144  * qwen4_ggml_row_bytes(QWEN4_GGML_TYPE_Q4_0, N_EMBD));
        cudaMalloc((void**)&d_wout,  N_EMBD * qwen4_ggml_row_bytes(QWEN4_GGML_TYPE_Q4_0, 6144));
        cudaMalloc((void**)&d_wa, 48 * N_EMBD * sizeof(uint16_t));
        cudaMalloc((void**)&d_wb, 48 * N_EMBD * sizeof(uint16_t));
        cudaMalloc((void**)&d_wconv, 10240 * 4 * sizeof(float));
        cudaMalloc((void**)&d_ssma, 48 * sizeof(float));
        cudaMalloc((void**)&d_dtbias, 48 * sizeof(float));
        cudaMalloc((void**)&d_ssmnorm, 128 * sizeof(float));
        cudaMalloc((void**)&d_conv_seq,  3 * 10240 * sizeof(float));
        cudaMalloc((void**)&d_conv_spec, 3 * 10240 * sizeof(float));
        cudaMalloc((void**)&d_ssm_seq,   48 * 128 * 128 * sizeof(float));
        cudaMalloc((void**)&d_ssm_spec,  48 * 128 * 128 * sizeof(float));
        cudaMalloc((void**)&d_y_seq,  M * N_EMBD * sizeof(float));
        cudaMalloc((void**)&d_y_spec, M * N_EMBD * sizeof(float));
        cudaMalloc((void**)&d_scratch, M * 40000 * sizeof(float));
        cudaMalloc(&d_q8_sc, M * qwen4_q8_1_bytes(10240));

        fill_q4_0_matrix_test(d_wqkv,  10240, N_EMBD, 0.1f);
        fill_q4_0_matrix_test(d_wgate, 6144,  N_EMBD, 0.1f);
        fill_q4_0_matrix_test(d_wout,  N_EMBD, 6144,  0.1f);
        for (int i = 0; i < M * N_EMBD; ++i) d_x[i] = 0.25f * std::sin(0.031f * float(i + 1));
        for (int i = 0; i < 48 * N_EMBD; ++i) {
            d_wa[i] = __nv_bfloat16::from_float(0.02f * std::cos(0.011f * float(i % 313))).__x;
            d_wb[i] = __nv_bfloat16::from_float(0.02f * std::sin(0.013f * float(i % 277))).__x;
        }
        for (int i = 0; i < 10240 * 4; ++i) d_wconv[i] = 0.2f * std::cos(0.05f * float(i % 97));
        for (int h = 0; h < 48; ++h) { d_ssma[h] = -0.15f; d_dtbias[h] = 0.1f; }
        for (int j = 0; j < 128; ++j) d_ssmnorm[j] = 1.0f;
        for (int i = 0; i < 3 * 10240; ++i) { float v = 0.05f * std::sin(0.01f * float(i)); d_conv_seq[i] = v; d_conv_spec[i] = v; }
        for (int i = 0; i < 48 * 128 * 128; ++i) { float v = 0.01f * std::cos(0.02f * float(i % 503)); d_ssm_seq[i] = v; d_ssm_spec[i] = v; }

        qwen4_quantize_q8_1_batchM_cuda(d_x, d_xq8, M, N_EMBD, 0);

        // Allocate rollback buffers for 36 GDN slots (slot 0 active, 1..35 nullptr)
        float** d_conv_ptrs = nullptr; cudaMalloc((void**)&d_conv_ptrs, 36 * sizeof(float*));
        float** d_ssm_ptrs  = nullptr; cudaMalloc((void**)&d_ssm_ptrs,  36 * sizeof(float*));
        for (int i = 0; i < 36; ++i) { d_conv_ptrs[i] = (i == 0) ? d_conv_spec : nullptr; d_ssm_ptrs[i] = (i == 0) ? d_ssm_spec : nullptr; }

        float *d_ckpt_conv = nullptr, *d_save_raw = nullptr, *d_ckpt_ssm = nullptr, *d_save_conv = nullptr, *d_save_g = nullptr, *d_save_b = nullptr;
        cudaMalloc((void**)&d_ckpt_conv, 3 * 10240 * sizeof(float));
        cudaMalloc((void**)&d_save_raw,  QWEN4_SPEC_MAX_M * 10240 * sizeof(float));
        cudaMalloc((void**)&d_ckpt_ssm,  48 * 128 * 128 * sizeof(float));
        cudaMalloc((void**)&d_save_conv, QWEN4_SPEC_MAX_M * 10240 * sizeof(float));
        cudaMalloc((void**)&d_save_g,    QWEN4_SPEC_MAX_M * 48 * sizeof(float));
        cudaMalloc((void**)&d_save_b,    QWEN4_SPEC_MAX_M * 48 * sizeof(float));

        // Run M=4 speculative prefill with checkpoint capture, then roll back to K_COMMIT=2
        qwen4_gdn_prefill_batchM_cuda(
            d_x, d_xq8, d_wqkv, QWEN4_GGML_TYPE_Q4_0, d_wgate, QWEN4_GGML_TYPE_Q4_0,
            d_wa, d_wb, d_wconv, d_ssma, d_dtbias, d_ssmnorm, d_wout, QWEN4_GGML_TYPE_Q4_0,
            d_conv_spec, d_ssm_spec, M, d_y_spec, d_scratch, d_q8_sc, eps, 0,
            d_ckpt_conv, d_save_raw, d_ckpt_ssm, d_save_conv, d_save_g, d_save_b);

        qwen4_rollback_spec_state_cuda(
            false, nullptr, nullptr, nullptr,
            d_conv_ptrs, d_ckpt_conv, d_save_raw,
            d_ssm_ptrs,  d_ckpt_ssm,  d_save_conv, d_save_g, d_save_b,
            nullptr, nullptr, nullptr, 0, K_COMMIT, 0);

        // Run K_COMMIT=2 sequential decode steps
        for (int m = 0; m < K_COMMIT; ++m) {
            qwen4_gdn_decode_cuda(
                d_x + m * N_EMBD, (const uint8_t*)d_xq8 + m * qwen4_q8_1_bytes(N_EMBD),
                d_wqkv, QWEN4_GGML_TYPE_Q4_0, d_wgate, QWEN4_GGML_TYPE_Q4_0,
                d_wa, d_wb, d_wconv, d_ssma, d_dtbias, d_ssmnorm, d_wout, QWEN4_GGML_TYPE_Q4_0,
                d_conv_seq, d_ssm_seq, d_y_seq + m * N_EMBD, d_scratch, d_q8_sc, eps, 0);
        }
        cudaDeviceSynchronize();

        float y_diff = 0.0f, conv_diff = 0.0f, ssm_diff = 0.0f;
        for (int i = 0; i < K_COMMIT * N_EMBD; ++i) y_diff = std::max(y_diff, std::fabs(d_y_seq[i] - d_y_spec[i]));
        for (int i = 0; i < 3 * 10240; ++i) conv_diff = std::max(conv_diff, std::fabs(d_conv_seq[i] - d_conv_spec[i]));
        for (int i = 0; i < 48 * 128 * 128; ++i) ssm_diff = std::max(ssm_diff, std::fabs(d_ssm_seq[i] - d_ssm_spec[i]));
        std::cout << "       Qwen4-Exp GDN Prefill+Rollback vs Seq y_diff=" << y_diff
                  << " conv_diff=" << conv_diff << " ssm_diff=" << ssm_diff << std::endl;
        TEST_CHECK(y_diff < 1e-3f && conv_diff < 1e-5f && ssm_diff < 1e-4f, "Qwen4-Exp GDN Rollback mismatch");

        cudaFree(d_x); cudaFree(d_xq8); cudaFree(d_wqkv); cudaFree(d_wgate); cudaFree(d_wout);
        cudaFree(d_wa); cudaFree(d_wb); cudaFree(d_wconv); cudaFree(d_ssma); cudaFree(d_dtbias); cudaFree(d_ssmnorm);
        cudaFree(d_conv_seq); cudaFree(d_conv_spec); cudaFree(d_ssm_seq); cudaFree(d_ssm_spec);
        cudaFree(d_y_seq); cudaFree(d_y_spec); cudaFree(d_scratch); cudaFree(d_q8_sc);
        cudaFree(d_conv_ptrs); cudaFree(d_ssm_ptrs);
        cudaFree(d_ckpt_conv); cudaFree(d_save_raw); cudaFree(d_ckpt_ssm); cudaFree(d_save_conv); cudaFree(d_save_g); cudaFree(d_save_b);
    }

    // 16c. DFlash2 5-Layer Block-Diffusion Propose Block + 23KB Selector Walk & Masked Argmax
    {
        const int vocab = 512;
        uint8_t *d_anc = nullptr, *d_msk = nullptr, *d_out_w = nullptr, *d_sel_proj = nullptr, *d_pred_cb = nullptr, *d_succ_cb = nullptr;
        float *d_fnorm = nullptr, *d_logits = nullptr, *d_work_f32 = nullptr, *d_qprobs = nullptr;
        void *d_work_q8 = nullptr;
        int32_t *d_toks7 = nullptr, *d_ndrafts = nullptr, *d_cands = nullptr, *d_arg_out = nullptr;

        const size_t emb_rb = qwen4_ggml_row_bytes(QWEN4_GGML_TYPE_Q4_0, N_EMBD);
        cudaMalloc((void**)&d_anc, emb_rb);
        cudaMalloc((void**)&d_msk, emb_rb);
        cudaMalloc((void**)&d_fnorm, N_EMBD * sizeof(float));
        cudaMalloc((void**)&d_out_w, vocab * emb_rb);
        cudaMalloc((void**)&d_sel_proj, 256 * emb_rb);
        cudaMalloc((void**)&d_pred_cb, vocab * qwen4_ggml_row_bytes(QWEN4_GGML_TYPE_Q4_0, 256));
        cudaMalloc((void**)&d_succ_cb, vocab * qwen4_ggml_row_bytes(QWEN4_GGML_TYPE_Q4_0, 256));
        cudaMalloc((void**)&d_logits, 7 * vocab * sizeof(float));
        cudaMalloc((void**)&d_work_f32, 512 * 1024 * sizeof(float));
        cudaMalloc(&d_work_q8, 64 * qwen4_q8_1_bytes(15360));
        cudaMalloc((void**)&d_toks7, 7 * sizeof(int32_t));
        cudaMalloc((void**)&d_ndrafts, sizeof(int32_t));
        cudaMalloc((void**)&d_cands, 7 * 16 * sizeof(int32_t));
        cudaMalloc((void**)&d_qprobs, 7 * 16 * sizeof(float));
        cudaMalloc((void**)&d_arg_out, 2 * sizeof(int32_t));

        fill_q4_0_matrix_test(d_anc, 1, N_EMBD, 0.1f);
        fill_q4_0_matrix_test(d_msk, 1, N_EMBD, 0.1f);
        fill_q4_0_matrix_test(d_out_w, vocab, N_EMBD, 0.1f);
        fill_q4_0_matrix_test(d_sel_proj, 256, N_EMBD, 0.1f);
        fill_q4_0_matrix_test(d_pred_cb, vocab, 256, 0.1f);
        fill_q4_0_matrix_test(d_succ_cb, vocab, 256, 0.1f);
        for (int j = 0; j < N_EMBD; ++j) d_fnorm[j] = 1.0f;

        // Shared layer weights across 5 DFlash2 layers for fast unit verification
        uint8_t *lw_qkv = nullptr, *lw_o = nullptr, *lw_gu = nullptr, *lw_dn = nullptr, *lw_ac = nullptr, *lw_mc = nullptr;
        float *lw_ln = nullptr, *lw_qk_n = nullptr, *lw_cb = nullptr;
        uint16_t *lw_kc = nullptr, *lw_vc = nullptr;
        cudaMalloc((void**)&lw_qkv, 6144 * emb_rb);
        cudaMalloc((void**)&lw_o,   N_EMBD * qwen4_ggml_row_bytes(QWEN4_GGML_TYPE_Q4_0, 4096));
        cudaMalloc((void**)&lw_gu,  15360 * emb_rb);
        cudaMalloc((void**)&lw_dn,  N_EMBD * qwen4_ggml_row_bytes(QWEN4_GGML_TYPE_Q4_0, 7680));
        cudaMalloc((void**)&lw_ac,  640 * emb_rb);
        cudaMalloc((void**)&lw_mc,  640 * emb_rb);
        cudaMalloc((void**)&lw_ln,  N_EMBD * sizeof(float));
        cudaMalloc((void**)&lw_qk_n, 128 * sizeof(float));
        cudaMalloc((void**)&lw_cb,  4 * N_EMBD * sizeof(float));
        cudaMalloc((void**)&lw_kc,  QWEN4_DFLASH2_KV_RING * 1024 * sizeof(uint16_t));
        cudaMalloc((void**)&lw_vc,  QWEN4_DFLASH2_KV_RING * 1024 * sizeof(uint16_t));

        fill_q4_0_matrix_test(lw_qkv, 6144, N_EMBD, 0.1f);
        fill_q4_0_matrix_test(lw_o,   N_EMBD, 4096, 0.1f);
        fill_q4_0_matrix_test(lw_gu,  15360, N_EMBD, 0.1f);
        fill_q4_0_matrix_test(lw_dn,  N_EMBD, 7680, 0.1f);
        fill_q4_0_matrix_test(lw_ac,  640, N_EMBD, 0.1f);
        fill_q4_0_matrix_test(lw_mc,  640, N_EMBD, 0.1f);
        for (int j = 0; j < N_EMBD; ++j) lw_ln[j] = 1.0f;
        for (int j = 0; j < 128; ++j) lw_qk_n[j] = 1.0f;
        for (int j = 0; j < 4 * N_EMBD; ++j) lw_cb[j] = 0.05f;
        cudaMemset(lw_kc, 0, QWEN4_DFLASH2_KV_RING * 1024 * sizeof(uint16_t));
        cudaMemset(lw_vc, 0, QWEN4_DFLASH2_KV_RING * 1024 * sizeof(uint16_t));

        Qwen4DFlash2LayerDevice layers[QWEN4_DFLASH2_LAYERS];
        for (int l = 0; l < QWEN4_DFLASH2_LAYERS; ++l) {
            layers[l].d_qkv_proj = lw_qkv;
            layers[l].d_k_proj   = lw_qkv + 4096 * emb_rb;
            layers[l].d_v_proj   = lw_qkv + 5120 * emb_rb;
            layers[l].d_o_proj   = lw_o;
            layers[l].d_gate_up_proj   = lw_gu;
            layers[l].d_down_proj      = lw_dn;
            layers[l].d_attn_conv_proj = lw_ac;
            layers[l].d_mlp_conv_proj  = lw_mc;
            layers[l].d_input_ln       = lw_ln;
            layers[l].d_post_attn_ln   = lw_ln;
            layers[l].d_q_norm         = lw_qk_n;
            layers[l].d_k_norm         = lw_qk_n;
            layers[l].d_attn_conv_base = lw_cb;
            layers[l].d_mlp_conv_base  = lw_cb;
            layers[l].d_k_cache        = lw_kc;
            layers[l].d_v_cache        = lw_vc;
        }

        uint16_t* d_taps = nullptr; cudaMalloc((void**)&d_taps, 2 * 5 * N_EMBD * sizeof(uint16_t));
        uint8_t*  d_fc   = nullptr; cudaMalloc((void**)&d_fc, N_EMBD * qwen4_ggml_row_bytes(QWEN4_GGML_TYPE_Q4_0, 5 * N_EMBD));
        fill_q4_0_matrix_test(d_fc, N_EMBD, 5 * N_EMBD, 0.1f);
        for (int i = 0; i < 2 * 5 * N_EMBD; ++i) d_taps[i] = __nv_bfloat16::from_float(0.1f).__x;

        qwen4_dflash2_append_kv_cuda(d_taps, 0, 2, d_fc, lw_ln, layers, d_work_f32, d_work_q8, eps, 0);
        qwen4_dflash2_propose_block_cuda(
            QWEN4_GGML_TYPE_Q4_0, d_anc, d_msk, 7, 2, layers, d_fnorm,
            QWEN4_GGML_TYPE_Q4_0, d_out_w, vocab,
            d_sel_proj, d_pred_cb, d_succ_cb,
            0.0f, 0.95f, 0.0f, 0.0f, 7, true, nullptr,
            d_logits, d_work_f32, d_work_q8,
            d_toks7, d_ndrafts, d_cands, d_qprobs, eps, 0);

        // Synchronize DFlash2 GPU work before mutating d_logits on CPU
        cudaDeviceSynchronize();

        // Also verify qwen4_argmax_f32_cuda with mask + idx_offset
        d_logits[10] = 999.0f; // masked out!
        d_logits[42] = 777.5f; // expected winner!
        qwen4_argmax_f32_cuda(d_logits, vocab, 110, -1, d_arg_out, 0, 100);
        cudaDeviceSynchronize();

        float win_val = ((float*)d_arg_out)[1];
        std::cout << "       DFlash2 Block Drafter proposed=" << d_ndrafts[0]
                  << " tok0=" << d_toks7[0]
                  << " | Masked Argmax id=" << d_arg_out[0] << " val=" << win_val << std::endl;
        TEST_CHECK(d_ndrafts[0] == 7, "DFlash2 num_drafts != 7");
        for (int e = 0; e < 7; ++e) {
            TEST_CHECK(d_toks7[e] >= 0 && d_toks7[e] < vocab, "DFlash2 invalid draft token ID");
        }
        TEST_CHECK(d_arg_out[0] == 142 && std::fabs(win_val - 777.5f) < 1e-3f, "qwen4_argmax_f32_cuda mask/offset failed");

        cudaFree(d_taps); cudaFree(d_fc);
        cudaFree(lw_qkv); cudaFree(lw_o); cudaFree(lw_gu); cudaFree(lw_dn); cudaFree(lw_ac); cudaFree(lw_mc);
        cudaFree(lw_ln); cudaFree(lw_qk_n); cudaFree(lw_cb); cudaFree(lw_kc); cudaFree(lw_vc);
        cudaFree(d_anc); cudaFree(d_msk); cudaFree(d_fnorm); cudaFree(d_out_w); cudaFree(d_sel_proj);
        cudaFree(d_pred_cb); cudaFree(d_succ_cb); cudaFree(d_logits); cudaFree(d_work_f32); cudaFree(d_work_q8);
        cudaFree(d_toks7); cudaFree(d_ndrafts); cudaFree(d_cands); cudaFree(d_qprobs); cudaFree(d_arg_out);
    }

    std::cout << "       PASS: Qwen4-Exp & DFlash2 Native Metal Kernels" << std::endl;
    return true;
}

int main() {
    std::cout << "==========================================================" << std::endl;
    std::cout << "  MinnieTheMoEcher — Metal Backend Test Suite (Apple M6)  " << std::endl;
    std::cout << "==========================================================" << std::endl;

    if (!test_device_and_memory()) return 1;
    if (!test_rmsnorm()) return 1;
    if (!test_softmax_argmax()) return 1;
    if (!test_accelerate_gemm()) return 1;
    if (!test_silu_mul()) return 1;
    if (!test_rope()) return 1;
    if (!test_gemv_int4_f32()) return 1;
    if (!test_gemv_int3_and_dequant()) return 1;
    if (!test_deltanet_recurrence()) return 1;
    if (!test_gemv_int4_gpu()) return 1;
    if (!test_gemv_int3_gpu()) return 1;
    if (!test_gqa_attention()) return 1;
    if (!test_qf4_kernels()) return 1;
    if (!test_nemotron_kernels()) return 1;
    if (!test_deepseek_v41_kernels()) return 1;
    if (!test_qwen4_exp_kernels()) return 1;

    std::cout << "==========================================================" << std::endl;
    std::cout << "  ALL TESTS PASSED ON APPLE SILICON METAL GPU!            " << std::endl;
    std::cout << "==========================================================" << std::endl;
    return 0;
}
