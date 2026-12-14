// cpu_blas_quant.inl — Multithreaded AVX2/AVX-512 Quantized GEMV, GEMM, MoE & Dequant Kernels

namespace moecher_cpu {

static __forceinline float apply_swiglu_f32(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = std::min(g, limit);
        u = std::clamp(u, -limit, limit);
    }
    return (g / (1.0f + std::exp(-g))) * u;
}

static __forceinline float dot_int4_row_f32(const uint8_t* w_row, const __nv_bfloat16* s_row, const float* x, int K) {
    const int nb = K / 32;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float sc = bf16_to_f32(s_row[b]);
        const uint8_t* qb = w_row + (size_t)b * 16;
        const float* xb = x + (size_t)b * 32;
        const __m128i raw = _mm_loadu_si128((const __m128i*)qb);
        const __m128i lo  = _mm_sub_epi8(_mm_and_si128(raw, _mm_set1_epi8(0x0F)), _mm_set1_epi8(8));
        const __m128i hi  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0F)), _mm_set1_epi8(8));
        const __m128i w0_15  = _mm_unpacklo_epi8(lo, hi);
        const __m128i w16_31 = _mm_unpackhi_epi8(lo, hi);
        __m256 acc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0_15)), _mm256_loadu_ps(xb + 0));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w0_15, 8))), _mm256_loadu_ps(xb + 8), acc);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w16_31)), _mm256_loadu_ps(xb + 16), acc);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w16_31, 8))), _mm256_loadu_ps(xb + 24), acc);
        sum += sc * hsum256_ps(acc);
    }
    return sum;
}

static inline void dot_int4_row_multi_f32(
    const uint8_t* __restrict__ w_row,
    const __nv_bfloat16* __restrict__ s_row,
    const float* __restrict__ x_base,
    size_t x_stride,
    int K,
    int n_toks,
    float* __restrict__ out_dots)
{
    const int nb = K / 32;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i eight8 = _mm_set1_epi8(8);
    int t = 0;
    for (; t + 4 <= n_toks; t += 4) {
        const float* x0 = x_base + (size_t)(t + 0) * x_stride;
        const float* x1 = x_base + (size_t)(t + 1) * x_stride;
        const float* x2 = x_base + (size_t)(t + 2) * x_stride;
        const float* x3 = x_base + (size_t)(t + 3) * x_stride;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const __m256 vsc = _mm256_set1_ps(bf16_to_f32(s_row[b]));
            const __m128i raw    = _mm_loadu_si128((const __m128i*)(w_row + (size_t)b * 16));
            const __m128i lo     = _mm_sub_epi8(_mm_and_si128(raw, mask0f), eight8);
            const __m128i hi     = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), eight8);
            const __m128i w0_15  = _mm_unpacklo_epi8(lo, hi);
            const __m128i w16_31 = _mm_unpackhi_epi8(lo, hi);
            const __m256 wf0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0_15)), vsc);
            const __m256 wf1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w0_15, 8))), vsc);
            const __m256 wf2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w16_31)), vsc);
            const __m256 wf3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w16_31, 8))), vsc);
            const size_t boff = (size_t)b * 32;
            a0 = _mm256_fmadd_ps(wf3, _mm256_loadu_ps(x0 + boff + 24), _mm256_fmadd_ps(wf2, _mm256_loadu_ps(x0 + boff + 16),
                 _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x0 + boff +  8), _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x0 + boff +  0), a0))));
            a1 = _mm256_fmadd_ps(wf3, _mm256_loadu_ps(x1 + boff + 24), _mm256_fmadd_ps(wf2, _mm256_loadu_ps(x1 + boff + 16),
                 _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x1 + boff +  8), _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x1 + boff +  0), a1))));
            a2 = _mm256_fmadd_ps(wf3, _mm256_loadu_ps(x2 + boff + 24), _mm256_fmadd_ps(wf2, _mm256_loadu_ps(x2 + boff + 16),
                 _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x2 + boff +  8), _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x2 + boff +  0), a2))));
            a3 = _mm256_fmadd_ps(wf3, _mm256_loadu_ps(x3 + boff + 24), _mm256_fmadd_ps(wf2, _mm256_loadu_ps(x3 + boff + 16),
                 _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x3 + boff +  8), _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x3 + boff +  0), a3))));
        }
        out_dots[t + 0] = hsum256_ps(a0);
        out_dots[t + 1] = hsum256_ps(a1);
        out_dots[t + 2] = hsum256_ps(a2);
        out_dots[t + 3] = hsum256_ps(a3);
    }
    for (; t < n_toks; ++t) {
        out_dots[t] = dot_int4_row_f32(w_row, s_row, x_base + (size_t)t * x_stride, K);
    }
}

static __forceinline float dot_int3_row_f32(const uint8_t* w_row, const __nv_bfloat16* s_row, const float* x, int K) {
    const int nb = K / 32;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float sc = bf16_to_f32(s_row[b]);
        const uint8_t* pb = w_row + (size_t)b * 12;
        uint32_t cw0 = read_u32_unaligned(pb + 0);
        uint32_t cw1 = read_u32_unaligned(pb + 4);
        uint32_t cw2 = read_u32_unaligned(pb + 8);
        uint32_t gw[4] = {
            cw0 & 0x00FFFFFFu,
            (cw0 >> 24) | ((cw1 & 0xFFFFu) << 8),
            (cw1 >> 16) | ((cw2 & 0xFFu) << 16),
            cw2 >> 8
        };
        float bsum = 0.0f;
        const float* xb = x + (size_t)b * 32;
        for (int g = 0; g < 4; ++g) {
            uint32_t v = gw[g];
            for (int j = 0; j < 8; ++j) {
                bsum += ((float)((v >> (3 * j)) & 7u) - 4.0f) * xb[g * 8 + j];
            }
        }
        sum += bsum * sc;
    }
    return sum;
}

static __forceinline float dot_mxfp4_row_f32(const uint8_t* w_row, const uint8_t* s_row, const float* x, int K) {
    const int nb = K / 32;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float sc = e8m0_to_f32(s_row[b]);
        const uint8_t* bw = w_row + (size_t)b * 16;
        const float* xb = x + (size_t)b * 32;
        const float d0 = dot_fp4_16_f32_avx2(bw + 0, xb + 0);
        const float d1 = dot_fp4_16_f32_avx2(bw + 8, xb + 16);
        sum += sc * (d0 + d1);
    }
    return sum;
}

static __forceinline float dot_nvfp4_row_f32(const uint8_t* w_row, const uint8_t* s_row, const float* x, int K) {
    const int ng = K / 16;
    float sum = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const float sc = fp8_e4m3_to_f32(s_row[g]);
        sum += sc * dot_fp4_16_f32_avx2(w_row + (size_t)g * 8, x + (size_t)g * 16);
    }
    return sum;
}

struct CpuMixedWorkTile {
    int32_t eid;
    int32_t count;
    int32_t tk_idx[8];
};

struct CpuMixedMoEState {
    std::vector<CpuMixedWorkTile> hot_tiles;
    std::vector<CpuMixedWorkTile> cold_tiles;
};

static inline CpuMixedMoEState& get_mixed_moe_state() {
    static CpuMixedMoEState st;
    return st;
}

} // namespace moecher_cpu

// ── BF16 GEMV / Batch GEMV ────────────────────────────────────────────────────

void gemv_bf16_batch_cuda(float* out, const __nv_bfloat16* W, const __nv_bfloat16* X, int N, int K, int M, cudaStream_t) {
    if (N <= 0 || K <= 0 || M <= 0 || !out || !W || !X) return;
    std::vector<float> X_f((size_t)M * (size_t)K);
    for (int m = 0; m < M; ++m) {
        moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)X + (size_t)m * K, X_f.data() + (size_t)m * K, K);
    }
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        float dots[32];
        for (int m_blk = 0; m_blk < M; m_blk += 32) {
            const int sub_m = std::min(32, M - m_blk);
            const float* x_sub = X_f.data() + (size_t)m_blk * K;
            for (int r = r0; r < r1; ++r) {
                const uint16_t* wr = (const uint16_t*)W + (size_t)r * K;
                moecher_cpu::dot_bf16_f32_multi_avx2(wr, x_sub, (size_t)K, K, sub_m, dots);
                for (int m = 0; m < sub_m; ++m) {
                    out[(size_t)(m_blk + m) * N + r] = dots[m];
                }
            }
        }
    });
}

void gemv_bf16_cuda(float* out, const __nv_bfloat16* W, const __nv_bfloat16* x, int N, int K, cudaStream_t s) {
    gemv_bf16_batch_cuda(out, W, x, N, K, 1, s);
}

void gemv_bf16_out_bf16_batch_cuda(__nv_bfloat16* out, const __nv_bfloat16* W, const __nv_bfloat16* X, int N, int K, int M, cudaStream_t) {
    if (N <= 0 || K <= 0 || M <= 0 || !out || !W || !X) return;
    std::vector<float> X_f((size_t)M * (size_t)K);
    for (int m = 0; m < M; ++m) {
        moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)X + (size_t)m * K, X_f.data() + (size_t)m * K, K);
    }
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        float dots[32];
        for (int m_blk = 0; m_blk < M; m_blk += 32) {
            const int sub_m = std::min(32, M - m_blk);
            const float* x_sub = X_f.data() + (size_t)m_blk * K;
            for (int r = r0; r < r1; ++r) {
                const uint16_t* wr = (const uint16_t*)W + (size_t)r * K;
                moecher_cpu::dot_bf16_f32_multi_avx2(wr, x_sub, (size_t)K, K, sub_m, dots);
                for (int m = 0; m < sub_m; ++m) {
                    out[(size_t)(m_blk + m) * N + r] = moecher_cpu::f32_to_bf16(dots[m]);
                }
            }
        }
    });
}

void gemv_bf16_out_bf16_cuda(__nv_bfloat16* out, const __nv_bfloat16* W, const __nv_bfloat16* x, int N, int K, cudaStream_t s) {
    gemv_bf16_out_bf16_batch_cuda(out, W, x, N, K, 1, s);
}

void deltanet_in_proj_ab_batch_cuda(
    __nv_bfloat16* out_a, __nv_bfloat16* out_b,
    const __nv_bfloat16* Wa, const __nv_bfloat16* Wb, const __nv_bfloat16* X,
    int N, int K, int M, cudaStream_t s)
{
    gemv_bf16_out_bf16_batch_cuda(out_a, Wa, X, N, K, M, s);
    gemv_bf16_out_bf16_batch_cuda(out_b, Wb, X, N, K, M, s);
}

// ── Q8_0 / Q2_K / IQ2_XXS (Backed by AVX2 / AVX-512 cpu_mmvq_row_dot) ─────────

static void cpu_ggml_bf16in_gemm(
    int32_t ty, void* out, bool out_f32, bool residual, bool relu2, float alpha,
    const __nv_bfloat16* X, const void* W, int M, int N, int K)
{
    if (M <= 0 || N <= 0 || K <= 0 || !out || !X || !W) return;
    const int nb = K / 32;
    std::vector<moecher::cpu_moe::block_q8_1> x_q8((size_t)M * (size_t)nb);
    moecher_cpu::cpu_parallel_for_chunks(M, 8, [&](int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            moecher_cpu::quantize_bf16_to_q8_1_row((const uint16_t*)X + (size_t)m * K, x_q8.data() + (size_t)m * nb, K);
        }
    });
    if (out_f32 && !relu2) {
        moecher_cpu::cpu_project_ggml_batchM(ty, W, nullptr, x_q8.data(), (float*)out, N, K, M, /*accum=*/residual, alpha);
        return;
    }
    std::vector<float> tmp_y((size_t)M * (size_t)N);
    moecher_cpu::cpu_project_ggml_batchM(ty, W, nullptr, x_q8.data(), tmp_y.data(), N, K, M, /*accum=*/false, alpha);
    const size_t total = (size_t)M * (size_t)N;
    moecher_cpu::cpu_parallel_for_chunks((int)total, 2048, [&](int i0, int i1) {
        if (out_f32) {
            float* of = (float*)out;
            for (int i = i0; i < i1; ++i) {
                float v = tmp_y[(size_t)i];
                if (relu2) v = (v > 0.0f) ? (v * v) : 0.0f;
                of[i] = residual ? (of[i] + v) : v;
            }
        } else {
            __nv_bfloat16* ob = (__nv_bfloat16*)out;
            for (int i = i0; i < i1; ++i) {
                float v = tmp_y[(size_t)i];
                if (relu2) v = (v > 0.0f) ? (v * v) : 0.0f;
                ob[i] = moecher_cpu::f32_to_bf16(residual ? (ob[i].to_float() + v) : v);
            }
        }
    });
}

void gemv_q8_0_cuda(__nv_bfloat16* out, const __nv_bfloat16* vec, const block_q8_0* weight, int rows, int cols, cudaStream_t) {
    cpu_ggml_bf16in_gemm(8, out, false, false, false, 1.0f, vec, weight, 1, rows, cols);
}
void gemv_q8_0_f32_cuda(float* out, const __nv_bfloat16* vec, const block_q8_0* weight, int rows, int cols, cudaStream_t) {
    cpu_ggml_bf16in_gemm(8, out, true, false, false, 1.0f, vec, weight, 1, rows, cols);
}
void gemv_q8_0_residual_cuda(__nv_bfloat16* inout, const __nv_bfloat16* vec, const block_q8_0* weight, int rows, int cols, cudaStream_t) {
    cpu_ggml_bf16in_gemm(8, inout, false, true, false, 1.0f, vec, weight, 1, rows, cols);
}
void gemm_q8_0_batch_cuda(__nv_bfloat16* out, const __nv_bfloat16* vec, const block_q8_0* weight, int M, int N, int K, cudaStream_t) {
    cpu_ggml_bf16in_gemm(8, out, false, false, false, 1.0f, vec, weight, M, N, K);
}
void gemm_q8_0_f32_batch_cuda(float* out, const __nv_bfloat16* vec, const block_q8_0* weight, int M, int N, int K, cudaStream_t) {
    cpu_ggml_bf16in_gemm(8, out, true, false, false, 1.0f, vec, weight, M, N, K);
}
void gemm_q8_0_residual_batch_cuda(__nv_bfloat16* inout, const __nv_bfloat16* vec, const block_q8_0* weight, int M, int N, int K, cudaStream_t) {
    cpu_ggml_bf16in_gemm(8, inout, false, true, false, 1.0f, vec, weight, M, N, K);
}
void q8_0_dequant_cuda(__nv_bfloat16* out, const block_q8_0* weight, int rows, int cols, cudaStream_t) {
    if (rows <= 0 || cols <= 0 || !out || !weight) return;
    const size_t rb = moecher_cpu::ggml_row_bytes_cpu(8, cols);
    moecher_cpu::cpu_parallel_for_chunks(rows, 32, [&](int r0, int r1) {
        std::vector<float> tmp((size_t)cols);
        for (int r = r0; r < r1; ++r) {
            moecher_cpu::dequant_ggml_row_to_f32_cpu(8, (const uint8_t*)weight + (size_t)r * rb, tmp.data(), cols);
            moecher_cpu::f32_to_bf16_vec(tmp.data(), (uint16_t*)(out + (size_t)r * cols), cols);
        }
    });
}

void gemv_q2_k_cuda(__nv_bfloat16* out, const __nv_bfloat16* vec, const block_q2_K* weight, int rows, int cols, cudaStream_t) {
    cpu_ggml_bf16in_gemm(10, out, false, false, false, 1.0f, vec, weight, 1, rows, cols);
}

void gemv_iq2_xxs_cuda(__nv_bfloat16* out, const __nv_bfloat16* vec, const block_iq2_xxs* weight, int rows, int cols, cudaStream_t) {
    cpu_ggml_bf16in_gemm(16, out, false, false, false, 1.0f, vec, weight, 1, rows, cols);
}
void gemv_iq2_xxs_relu2_cuda(__nv_bfloat16* out, const __nv_bfloat16* vec, const block_iq2_xxs* weight, int rows, int cols, cudaStream_t) {
    cpu_ggml_bf16in_gemm(16, out, false, false, true, 1.0f, vec, weight, 1, rows, cols);
}
void gemv_iq2_xxs_residual_cuda(__nv_bfloat16* inout, const __nv_bfloat16* vec, const block_iq2_xxs* weight, int rows, int cols, cudaStream_t) {
    cpu_ggml_bf16in_gemm(16, inout, false, true, false, 1.0f, vec, weight, 1, rows, cols);
}
void gemv_iq2_xxs_scaled_residual_cuda(__nv_bfloat16* inout, const __nv_bfloat16* vec, const block_iq2_xxs* weight, float alpha, int rows, int cols, cudaStream_t) {
    cpu_ggml_bf16in_gemm(16, inout, false, true, false, alpha, vec, weight, 1, rows, cols);
}
void gemm_iq2_xxs_relu2_batch_cuda(__nv_bfloat16* out, const __nv_bfloat16* vec, const block_iq2_xxs* weight, int M, int N, int K, cudaStream_t) {
    cpu_ggml_bf16in_gemm(16, out, false, false, true, 1.0f, vec, weight, M, N, K);
}
void gemm_iq2_xxs_residual_batch_cuda(__nv_bfloat16* inout, const __nv_bfloat16* vec, const block_iq2_xxs* weight, int M, int N, int K, cudaStream_t) {
    cpu_ggml_bf16in_gemm(16, inout, false, true, false, 1.0f, vec, weight, M, N, K);
}
void iq2_xxs_dequant_cuda(__nv_bfloat16* out, const block_iq2_xxs* weight, int rows, int cols, cudaStream_t) {
    if (rows <= 0 || cols <= 0 || !out || !weight) return;
    const size_t rb = moecher_cpu::ggml_row_bytes_cpu(16, cols);
    moecher_cpu::cpu_parallel_for_chunks(rows, 32, [&](int r0, int r1) {
        std::vector<float> tmp((size_t)cols);
        for (int r = r0; r < r1; ++r) {
            moecher_cpu::dequant_ggml_row_to_f32_cpu(16, (const uint8_t*)weight + (size_t)r * rb, tmp.data(), cols);
            moecher_cpu::f32_to_bf16_vec(tmp.data(), (uint16_t*)(out + (size_t)r * cols), cols);
        }
    });
}

void gemv_iq2_xxs_swiglu_fused_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec,
    const block_iq2_xxs* w1, const block_iq2_xxs* w3,
    int N, int K, float swiglu_limit, cudaStream_t)
{
    if (N <= 0 || K <= 0 || !out || !vec || !w1 || !w3) return;
    std::vector<moecher::cpu_moe::block_q8_1> x_q8((size_t)(K / 32));
    moecher_cpu::quantize_bf16_to_q8_1_row((const uint16_t*)vec, x_q8.data(), K);
    const size_t rb = moecher_cpu::ggml_row_bytes_cpu(16, K);
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            float g = moecher::cpu_moe::cpu_mmvq_row_dot(16, (const uint8_t*)w1 + (size_t)r * rb, x_q8.data(), K);
            float u = moecher::cpu_moe::cpu_mmvq_row_dot(16, (const uint8_t*)w3 + (size_t)r * rb, x_q8.data(), K);
            out[r] = moecher_cpu::f32_to_bf16(moecher_cpu::apply_swiglu_f32(g, u, swiglu_limit));
        }
    });
}

// ── MXFP4 (FP4 E2M1 + E8M0 Block-32) Kernels ──────────────────────────────────

static void cpu_mxfp4_gemm_impl(
    void* out, bool out_f32, bool residual,
    const __nv_bfloat16* A, const uint8_t* weight, const uint8_t* scale,
    int N, int K, int M)
{
    if (N <= 0 || K <= 0 || M <= 0 || !out || !A || !weight || !scale) return;
    std::vector<float> A_f((size_t)M * (size_t)K);
    for (int m = 0; m < M; ++m) {
        moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)A + (size_t)m * K, A_f.data() + (size_t)m * K, K);
    }
    const int nb = K / 32;
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = weight + (size_t)r * (K / 2);
            const uint8_t* sr = scale  + (size_t)r * nb;
            for (int m = 0; m < M; ++m) {
                float v = moecher_cpu::dot_mxfp4_row_f32(wr, sr, A_f.data() + (size_t)m * K, K);
                const size_t idx = (size_t)m * N + r;
                if (out_f32) {
                    float* of = (float*)out;
                    of[idx] = residual ? (of[idx] + v) : v;
                } else {
                    __nv_bfloat16* ob = (__nv_bfloat16*)out;
                    ob[idx] = moecher_cpu::f32_to_bf16(residual ? (ob[idx].to_float() + v) : v);
                }
            }
        }
    });
}

void gemv_fp4_cuda(__nv_bfloat16* out, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* scale, int N, int K, cudaStream_t) {
    cpu_mxfp4_gemm_impl(out, false, false, vec, weight, scale, N, K, 1);
}
void gemv_fp4_f32_cuda(float* out, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* scale, int N, int K, cudaStream_t) {
    cpu_mxfp4_gemm_impl(out, true, false, vec, weight, scale, N, K, 1);
}
void gemv_fp4_residual_cuda(__nv_bfloat16* inout, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* scale, int N, int K, cudaStream_t) {
    cpu_mxfp4_gemm_impl(inout, false, true, vec, weight, scale, N, K, 1);
}
void gemm_fp4_batch_cuda(__nv_bfloat16* out, const __nv_bfloat16* A, const uint8_t* weight, const uint8_t* scale, int N, int K, int M, cudaStream_t) {
    cpu_mxfp4_gemm_impl(out, false, false, A, weight, scale, N, K, M);
}
void gemm_fp4_f32_batch_cuda(float* out, const __nv_bfloat16* A, const uint8_t* weight, const uint8_t* scale, int N, int K, int M, cudaStream_t) {
    cpu_mxfp4_gemm_impl(out, true, false, A, weight, scale, N, K, M);
}
void gemm_fp4_residual_batch_cuda(__nv_bfloat16* inout, const __nv_bfloat16* A, const uint8_t* weight, const uint8_t* scale, int N, int K, int M, cudaStream_t) {
    cpu_mxfp4_gemm_impl(inout, false, true, A, weight, scale, N, K, M);
}

void gemm_fp4_swiglu_fused_batch_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* A,
    const uint8_t* gate_weight, const uint8_t* gate_scale,
    const uint8_t* up_weight, const uint8_t* up_scale,
    int N, int K, int M, float swiglu_limit, cudaStream_t)
{
    if (N <= 0 || K <= 0 || M <= 0 || !out || !A || !gate_weight || !gate_scale || !up_weight || !up_scale) return;
    std::vector<float> A_f((size_t)M * (size_t)K);
    for (int m = 0; m < M; ++m) {
        moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)A + (size_t)m * K, A_f.data() + (size_t)m * K, K);
    }
    const int nb = K / 32;
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* gwr = gate_weight + (size_t)r * (K / 2);
            const uint8_t* gsr = gate_scale  + (size_t)r * nb;
            const uint8_t* uwr = up_weight   + (size_t)r * (K / 2);
            const uint8_t* usr = up_scale    + (size_t)r * nb;
            for (int m = 0; m < M; ++m) {
                const float* xm = A_f.data() + (size_t)m * K;
                float g = moecher_cpu::dot_mxfp4_row_f32(gwr, gsr, xm, K);
                float u = moecher_cpu::dot_mxfp4_row_f32(uwr, usr, xm, K);
                out[(size_t)m * N + r] = moecher_cpu::f32_to_bf16(moecher_cpu::apply_swiglu_f32(g, u, swiglu_limit));
            }
        }
    });
}

void gemv_fp4_swiglu_fused_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec,
    const uint8_t* gate_weight, const uint8_t* gate_scale,
    const uint8_t* up_weight, const uint8_t* up_scale,
    int N, int K, float swiglu_limit, cudaStream_t s)
{
    gemm_fp4_swiglu_fused_batch_cuda(out, vec, gate_weight, gate_scale, up_weight, up_scale, N, K, 1, swiglu_limit, s);
}

void quantize_bf16_to_fp4_e2m1_cuda(uint8_t* A_fp4, uint8_t* A_scale, const __nv_bfloat16* A, int M, int K, cudaStream_t) {
    if (M <= 0 || K <= 0 || !A_fp4 || !A_scale || !A) return;
    const int nb = K / 32;
    moecher_cpu::cpu_parallel_for_chunks(M, 4, [&](int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const __nv_bfloat16* row_in = A + (size_t)m * K;
            uint8_t* row_q = A_fp4 + (size_t)m * (K / 2);
            uint8_t* row_s = A_scale + (size_t)m * nb;
            for (int b = 0; b < nb; ++b) {
                float vals[32];
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    vals[i] = row_in[b * 32 + i].to_float();
                    amax = std::max(amax, std::fabs(vals[i]));
                }
                uint8_t e8 = moecher_cpu::f32_to_e8m0(amax);
                row_s[b] = e8;
                float sc = moecher_cpu::e8m0_to_f32(e8);
                float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                for (int i = 0; i < 16; ++i) {
                    uint8_t n0 = moecher_cpu::f32_to_fp4_e2m1(vals[2 * i + 0] * inv_s);
                    uint8_t n1 = moecher_cpu::f32_to_fp4_e2m1(vals[2 * i + 1] * inv_s);
                    row_q[b * 16 + i] = (uint8_t)(n0 | (n1 << 4));
                }
            }
        }
    });
}

static void cpu_dequant_fp4_act(const uint8_t* A_fp4, const uint8_t* A_scale, float* A_f, int M, int K) {
    const int nb = K / 32;
    for (int m = 0; m < M; ++m) {
        const uint8_t* rq = A_fp4 + (size_t)m * (K / 2);
        const uint8_t* rs = A_scale + (size_t)m * nb;
        float* rf = A_f + (size_t)m * K;
        for (int b = 0; b < nb; ++b) {
            float sc = moecher_cpu::e8m0_to_f32(rs[b]);
            for (int i = 0; i < 16; ++i) {
                uint8_t byte_v = rq[b * 16 + i];
                rf[b * 32 + 2 * i + 0] = moecher_cpu::fp4_e2m1_to_f32(byte_v & 0x0Fu) * sc;
                rf[b * 32 + 2 * i + 1] = moecher_cpu::fp4_e2m1_to_f32(byte_v >> 4) * sc;
            }
        }
    }
}

void gemm_fp4_blackwell_tensorcore_cuda(
    __nv_bfloat16* out, const uint8_t* A_fp4, const uint8_t* A_scale,
    const uint8_t* weight, const uint8_t* scale, int N, int K, int M, cudaStream_t)
{
    if (N <= 0 || K <= 0 || M <= 0 || !out || !A_fp4 || !A_scale || !weight || !scale) return;
    std::vector<float> A_f((size_t)M * (size_t)K);
    cpu_dequant_fp4_act(A_fp4, A_scale, A_f.data(), M, K);
    const int nb = K / 32;
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            for (int m = 0; m < M; ++m) {
                float v = moecher_cpu::dot_mxfp4_row_f32(weight + (size_t)r * (K / 2), scale + (size_t)r * nb, A_f.data() + (size_t)m * K, K);
                out[(size_t)m * N + r] = moecher_cpu::f32_to_bf16(v);
            }
        }
    });
}

void gemm_fp4_f32_blackwell_tensorcore_cuda(
    float* out, const uint8_t* A_fp4, const uint8_t* A_scale,
    const uint8_t* weight, const uint8_t* scale, int N, int K, int M, cudaStream_t)
{
    if (N <= 0 || K <= 0 || M <= 0 || !out || !A_fp4 || !A_scale || !weight || !scale) return;
    std::vector<float> A_f((size_t)M * (size_t)K);
    cpu_dequant_fp4_act(A_fp4, A_scale, A_f.data(), M, K);
    const int nb = K / 32;
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            for (int m = 0; m < M; ++m) {
                out[(size_t)m * N + r] = moecher_cpu::dot_mxfp4_row_f32(weight + (size_t)r * (K / 2), scale + (size_t)r * nb, A_f.data() + (size_t)m * K, K);
            }
        }
    });
}

void gemm_fp4_residual_blackwell_tensorcore_cuda(
    __nv_bfloat16* inout, const uint8_t* A_fp4, const uint8_t* A_scale,
    const uint8_t* weight, const uint8_t* scale, int N, int K, int M, cudaStream_t)
{
    if (N <= 0 || K <= 0 || M <= 0 || !inout || !A_fp4 || !A_scale || !weight || !scale) return;
    std::vector<float> A_f((size_t)M * (size_t)K);
    cpu_dequant_fp4_act(A_fp4, A_scale, A_f.data(), M, K);
    const int nb = K / 32;
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            for (int m = 0; m < M; ++m) {
                float v = moecher_cpu::dot_mxfp4_row_f32(weight + (size_t)r * (K / 2), scale + (size_t)r * nb, A_f.data() + (size_t)m * K, K);
                size_t idx = (size_t)m * N + r;
                inout[idx] = moecher_cpu::f32_to_bf16(inout[idx].to_float() + v);
            }
        }
    });
}

void gemm_fp4_swiglu_blackwell_tensorcore_cuda(
    __nv_bfloat16* out, const uint8_t* A_fp4, const uint8_t* A_scale,
    const uint8_t* gate_weight, const uint8_t* gate_scale,
    const uint8_t* up_weight, const uint8_t* up_scale,
    int N, int K, int M, float swiglu_limit, cudaStream_t)
{
    if (N <= 0 || K <= 0 || M <= 0 || !out || !A_fp4 || !A_scale) return;
    std::vector<float> A_f((size_t)M * (size_t)K);
    cpu_dequant_fp4_act(A_fp4, A_scale, A_f.data(), M, K);
    const int nb = K / 32;
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            for (int m = 0; m < M; ++m) {
                const float* xm = A_f.data() + (size_t)m * K;
                float g = moecher_cpu::dot_mxfp4_row_f32(gate_weight + (size_t)r * (K / 2), gate_scale + (size_t)r * nb, xm, K);
                float u = moecher_cpu::dot_mxfp4_row_f32(up_weight   + (size_t)r * (K / 2), up_scale   + (size_t)r * nb, xm, K);
                out[(size_t)m * N + r] = moecher_cpu::f32_to_bf16(moecher_cpu::apply_swiglu_f32(g, u, swiglu_limit));
            }
        }
    });
}

// ── NVFP4 (Block-16 FP8_E4M3 + scale_2) & Sparse 2:4 NVFP4 Kernels ────────────

static void cpu_nvfp4_gemm_impl(
    void* out, bool out_f32, bool residual, bool relu2, float scale_2, float alpha,
    const __nv_bfloat16* mat, const uint8_t* weight, const uint8_t* scale_fp8,
    int M, int N, int K)
{
    if (M <= 0 || N <= 0 || K <= 0 || !out || !mat || !weight || !scale_fp8) return;
    std::vector<float> X_f((size_t)M * (size_t)K);
    for (int m = 0; m < M; ++m) {
        moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)mat + (size_t)m * K, X_f.data() + (size_t)m * K, K);
    }
    const int ng = K / 16;
    const float mult = scale_2 * alpha;
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = weight    + (size_t)r * (K / 2);
            const uint8_t* sr = scale_fp8 + (size_t)r * ng;
            for (int m = 0; m < M; ++m) {
                float v = moecher_cpu::dot_nvfp4_row_f32(wr, sr, X_f.data() + (size_t)m * K, K) * mult;
                if (relu2) v = (v > 0.0f) ? (v * v) : 0.0f;
                const size_t idx = (size_t)m * N + r;
                if (out_f32) {
                    float* of = (float*)out;
                    of[idx] = residual ? (of[idx] + v) : v;
                } else {
                    __nv_bfloat16* ob = (__nv_bfloat16*)out;
                    ob[idx] = moecher_cpu::f32_to_bf16(residual ? (ob[idx].to_float() + v) : v);
                }
            }
        }
    });
}

void gemv_nvfp4_cuda(__nv_bfloat16* out, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* scale_fp8, float scale_2, int N, int K, cudaStream_t) {
    cpu_nvfp4_gemm_impl(out, false, false, false, scale_2, 1.0f, vec, weight, scale_fp8, 1, N, K);
}
void gemv_nvfp4_f32_cuda(float* out, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* scale_fp8, float scale_2, int N, int K, cudaStream_t) {
    cpu_nvfp4_gemm_impl(out, true, false, false, scale_2, 1.0f, vec, weight, scale_fp8, 1, N, K);
}
void gemv_nvfp4_relu2_cuda(__nv_bfloat16* out, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* scale_fp8, float scale_2, int N, int K, cudaStream_t) {
    cpu_nvfp4_gemm_impl(out, false, false, true, scale_2, 1.0f, vec, weight, scale_fp8, 1, N, K);
}
void gemv_nvfp4_residual_cuda(__nv_bfloat16* inout, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* scale_fp8, float scale_2, int N, int K, cudaStream_t) {
    cpu_nvfp4_gemm_impl(inout, false, true, false, scale_2, 1.0f, vec, weight, scale_fp8, 1, N, K);
}
void gemv_nvfp4_scaled_residual_cuda(__nv_bfloat16* inout, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* scale_fp8, float scale_2, float alpha, int N, int K, cudaStream_t) {
    cpu_nvfp4_gemm_impl(inout, false, true, false, scale_2, alpha, vec, weight, scale_fp8, 1, N, K);
}
void gemm_nvfp4_batch_cuda(__nv_bfloat16* out, const __nv_bfloat16* mat, const uint8_t* weight, const uint8_t* scale_fp8, float scale_2, int M, int N, int K, cudaStream_t) {
    cpu_nvfp4_gemm_impl(out, false, false, false, scale_2, 1.0f, mat, weight, scale_fp8, M, N, K);
}
void gemm_nvfp4_relu2_batch_cuda(__nv_bfloat16* out, const __nv_bfloat16* mat, const uint8_t* weight, const uint8_t* scale_fp8, float scale_2, int M, int N, int K, cudaStream_t) {
    cpu_nvfp4_gemm_impl(out, false, false, true, scale_2, 1.0f, mat, weight, scale_fp8, M, N, K);
}
void gemm_nvfp4_residual_batch_cuda(__nv_bfloat16* inout, const __nv_bfloat16* mat, const uint8_t* weight, const uint8_t* scale_fp8, float scale_2, int M, int N, int K, cudaStream_t) {
    cpu_nvfp4_gemm_impl(inout, false, true, false, scale_2, 1.0f, mat, weight, scale_fp8, M, N, K);
}

void nvfp4_dequant_cuda(__nv_bfloat16* out, const uint8_t* weight, const uint8_t* scale_fp8, float scale_2, int rows, int cols, cudaStream_t) {
    if (rows <= 0 || cols <= 0 || !out || !weight || !scale_fp8) return;
    const int ng = cols / 16;
    moecher_cpu::cpu_parallel_for_chunks(rows, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = weight    + (size_t)r * (cols / 2);
            const uint8_t* sr = scale_fp8 + (size_t)r * ng;
            __nv_bfloat16* orow = out + (size_t)r * cols;
            for (int g = 0; g < ng; ++g) {
                float sc = moecher_cpu::fp8_e4m3_to_f32(sr[g]) * scale_2;
                for (int b = 0; b < 8; ++b) {
                    uint8_t bv = wr[g * 8 + b];
                    orow[g * 16 + 2 * b + 0] = moecher_cpu::f32_to_bf16(moecher_cpu::fp4_e2m1_to_f32(bv & 0x0Fu) * sc);
                    orow[g * 16 + 2 * b + 1] = moecher_cpu::f32_to_bf16(moecher_cpu::fp4_e2m1_to_f32(bv >> 4) * sc);
                }
            }
        }
    });
}

static inline float cpu_sparse_nvfp4_row_dot(const uint8_t* w_row, const uint8_t* m_row, const uint8_t* s_row, const float* x, int K) {
    const int nb = K / 32;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        float sc = s_row ? std::ldexp(1.0f, (int)s_row[b] - 127) : 0.0f;
        uint64_t wc = 0;
        uint32_t mc = 0;
        std::memcpy(&wc, w_row + (size_t)b * 8, 8);
        std::memcpy(&mc, m_row + (size_t)b * 4, 4);
        const float* xb = x + (size_t)b * 32;
        float bsum = 0.0f;
        for (int c = 0; c < 8; ++c) {
            uint32_t nib = (mc >> (c * 4)) & 0x0Fu;
            uint32_t wb  = (uint32_t)((wc >> (c * 8)) & 0xFFULL);
            bsum += moecher_cpu::fp4_e2m1_to_f32(wb & 0x0Fu) * xb[c * 4 + (nib & 3u)]
                  + moecher_cpu::fp4_e2m1_to_f32((wb >> 4) & 0x0Fu) * xb[c * 4 + ((nib >> 2) & 3u)];
        }
        sum += bsum * sc;
    }
    return sum;
}

void gemv_sparse_nvfp4_cuda(__nv_bfloat16* out, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* meta, const uint8_t* scale, int N, int K, cudaStream_t) {
    if (N <= 0 || K <= 0 || !out || !vec || !weight || !meta || !scale) return;
    std::vector<float> xf((size_t)K);
    moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)vec, xf.data(), K);
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            float v = cpu_sparse_nvfp4_row_dot(weight + (size_t)r * (K / 4), meta + (size_t)r * (K / 8), scale + (size_t)r * (K / 32), xf.data(), K);
            out[r] = moecher_cpu::f32_to_bf16(v);
        }
    });
}

void gemv_sparse_nvfp4_swiglu_fused_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec,
    const uint8_t* gw, const uint8_t* gm, const uint8_t* gs,
    const uint8_t* uw, const uint8_t* um, const uint8_t* us,
    int N, int K, float swiglu_limit, cudaStream_t)
{
    if (N <= 0 || K <= 0 || !out || !vec) return;
    std::vector<float> xf((size_t)K);
    moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)vec, xf.data(), K);
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            float g = cpu_sparse_nvfp4_row_dot(gw + (size_t)r * (K / 4), gm + (size_t)r * (K / 8), gs + (size_t)r * (K / 32), xf.data(), K);
            float u = cpu_sparse_nvfp4_row_dot(uw + (size_t)r * (K / 4), um + (size_t)r * (K / 8), us + (size_t)r * (K / 32), xf.data(), K);
            out[r] = moecher_cpu::f32_to_bf16(moecher_cpu::apply_swiglu_f32(g, u, swiglu_limit));
        }
    });
}

// ── FP8 E4M3 Kernels ──────────────────────────────────────────────────────────

void gemv_fp8_cuda(__nv_bfloat16* out, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* scale, int rows, int cols, int block_size, cudaStream_t) {
    if (rows <= 0 || cols <= 0 || block_size <= 0 || !out || !vec || !weight || !scale) return;
    std::vector<float> xf((size_t)cols);
    moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)vec, xf.data(), cols);
    const int sc_cols = (cols + block_size - 1) / block_size;
    moecher_cpu::cpu_parallel_for_chunks(rows, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = weight + (size_t)r * cols;
            const int br = r / block_size;
            float sum = 0.0f;
            for (int c0 = 0; c0 < cols; c0 += block_size) {
                const int c1 = std::min(cols, c0 + block_size);
                const float sv = moecher_cpu::e8m0_to_f32(scale[br * sc_cols + (c0 / block_size)]);
                float bsum = 0.0f;
                for (int c = c0; c < c1; ++c) bsum += moecher_cpu::fp8_e4m3_to_f32(wr[c]) * xf[c];
                sum += bsum * sv;
            }
            out[r] = moecher_cpu::f32_to_bf16(sum);
        }
    });
}

void gemv_fp8_grouped_batch_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec,
    const uint8_t* weight, const uint8_t* scale,
    int M, int N, int K, int groups, int block_size, cudaStream_t)
{
    if (M <= 0 || N <= 0 || K <= 0 || groups <= 0 || block_size <= 0 || !out || !vec || !weight || !scale) return;
    const int sc_cols = (K + block_size - 1) / block_size;
    const int sc_rows = (N + block_size - 1) / block_size;
    moecher_cpu::cpu_parallel_for_chunks(groups * N, 32, [&](int idx0, int idx1) {
        std::vector<float> xf((size_t)K);
        for (int idx = idx0; idx < idx1; ++idx) {
            const int g = idx / N;
            const int r = idx % N;
            const uint8_t* gw = weight + (size_t)g * N * K + (size_t)r * K;
            const uint8_t* gs = scale  + (size_t)g * sc_rows * sc_cols + (size_t)(r / block_size) * sc_cols;
            for (int m = 0; m < M; ++m) {
                moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)(vec + ((size_t)m * groups + g) * K), xf.data(), K);
                float sum = 0.0f;
                for (int c0 = 0; c0 < K; c0 += block_size) {
                    const int c1 = std::min(K, c0 + block_size);
                    const float sv = moecher_cpu::e8m0_to_f32(gs[c0 / block_size]);
                    float bsum = 0.0f;
                    for (int c = c0; c < c1; ++c) bsum += moecher_cpu::fp8_e4m3_to_f32(gw[c]) * xf[c];
                    sum += bsum * sv;
                }
                out[((size_t)m * groups + g) * N + r] = moecher_cpu::f32_to_bf16(sum);
            }
        }
    });
}

void gemv_fp8_grouped_cuda(__nv_bfloat16* out, const __nv_bfloat16* vec, const uint8_t* weight, const uint8_t* scale, int rows, int cols, int groups, int block_size, cudaStream_t s) {
    gemv_fp8_grouped_batch_cuda(out, vec, weight, scale, 1, rows, cols, groups, block_size, s);
}

static void cpu_fp8_scalar_gemm_impl(__nv_bfloat16* out, bool residual, const __nv_bfloat16* mat, const uint8_t* weight, float scale_val, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0 || !out || !mat || !weight) return;
    std::vector<float> X_f((size_t)M * (size_t)K);
    for (int m = 0; m < M; ++m) {
        moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)mat + (size_t)m * K, X_f.data() + (size_t)m * K, K);
    }
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = weight + (size_t)r * K;
            for (int m = 0; m < M; ++m) {
                const float* xm = X_f.data() + (size_t)m * K;
                float s = 0.0f;
                for (int c = 0; c < K; ++c) s += moecher_cpu::fp8_e4m3_to_f32(wr[c]) * xm[c];
                s *= scale_val;
                size_t idx = (size_t)m * N + r;
                out[idx] = moecher_cpu::f32_to_bf16(residual ? (out[idx].to_float() + s) : s);
            }
        }
    });
}

void gemv_fp8_scalar_scale_cuda(__nv_bfloat16* out, const __nv_bfloat16* vec, const uint8_t* weight, float scale_val, int N, int K, cudaStream_t) {
    cpu_fp8_scalar_gemm_impl(out, false, vec, weight, scale_val, 1, N, K);
}
void gemv_fp8_scalar_scale_residual_cuda(__nv_bfloat16* inout, const __nv_bfloat16* vec, const uint8_t* weight, float scale_val, int N, int K, cudaStream_t) {
    cpu_fp8_scalar_gemm_impl(inout, true, vec, weight, scale_val, 1, N, K);
}
void gemm_fp8_scalar_scale_batch_cuda(__nv_bfloat16* out, const __nv_bfloat16* mat, const uint8_t* weight, float scale_val, int M, int N, int K, cudaStream_t) {
    cpu_fp8_scalar_gemm_impl(out, false, mat, weight, scale_val, M, N, K);
}
void gemm_fp8_scalar_scale_residual_batch_cuda(__nv_bfloat16* inout, const __nv_bfloat16* mat, const uint8_t* weight, float scale_val, int M, int N, int K, cudaStream_t) {
    cpu_fp8_scalar_gemm_impl(inout, true, mat, weight, scale_val, M, N, K);
}

void fp8_dequant_cuda(__nv_bfloat16* out, const uint8_t* weight, const uint8_t* scale, int rows, int cols, int block_size, cudaStream_t) {
    if (rows <= 0 || cols <= 0 || block_size <= 0 || !out || !weight || !scale) return;
    const int sc_cols = (cols + block_size - 1) / block_size;
    moecher_cpu::cpu_parallel_for_chunks(rows, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const int br = r / block_size;
            for (int c = 0; c < cols; ++c) {
                float sv = moecher_cpu::e8m0_to_f32(scale[br * sc_cols + (c / block_size)]);
                out[(size_t)r * cols + c] = moecher_cpu::f32_to_bf16(moecher_cpu::fp8_e4m3_to_f32(weight[(size_t)r * cols + c]) * sv);
            }
        }
    });
}

void quantize_bf16_to_fp8_e4m3_cuda(uint8_t* out, const __nv_bfloat16* in, int total_elements, cudaStream_t) {
    if (total_elements <= 0 || !out || !in) return;
    moecher_cpu::cpu_parallel_for_chunks(total_elements, 4096, [&](int i0, int i1) {
        for (int i = i0; i < i1; ++i) out[i] = moecher_cpu::f32_to_fp8_e4m3(in[i].to_float());
    });
}

// ── INT2 / INT3 / INT4 Kernels ────────────────────────────────────────────────

void gemv_int2_cuda(__nv_bfloat16* out, const __nv_bfloat16* vec, const uint8_t* weight, const __nv_bfloat16* scale_min, int rows, int cols_packed, int block_size, cudaStream_t) {
    if (rows <= 0 || cols_packed <= 0 || block_size <= 0 || !out || !vec || !weight || !scale_min) return;
    const int cols = cols_packed * 4;
    const int blocks = cols / block_size;
    std::vector<float> xf((size_t)cols);
    moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)vec, xf.data(), cols);
    moecher_cpu::cpu_parallel_for_chunks(rows, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = weight + (size_t)r * cols_packed;
            const __nv_bfloat16* rs = scale_min + (size_t)r * blocks;
            const __nv_bfloat16* rm = scale_min + (size_t)(rows + r) * blocks;
            float sum = 0.0f;
            for (int bp = 0; bp < cols_packed; ++bp) {
                uint8_t b = wr[bp];
                int bc = (bp * 4) / block_size;
                float s = rs[bc].to_float();
                float m = rm[bc].to_float();
                for (int j = 0; j < 4; ++j) {
                    float q = (float)((b >> (2 * j)) & 0x03u);
                    sum += (q * s + m) * xf[bp * 4 + j];
                }
            }
            out[r] = moecher_cpu::f32_to_bf16(sum);
        }
    });
}

static void cpu_int3_gemm_impl(__nv_bfloat16* out, bool residual, const __nv_bfloat16* A, const uint8_t* weight, const __nv_bfloat16* scale, int N, int K, int M) {
    if (N <= 0 || K <= 0 || M <= 0 || !out || !A || !weight || !scale) return;
    std::vector<float> A_f((size_t)M * (size_t)K);
    for (int m = 0; m < M; ++m) moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)A + (size_t)m * K, A_f.data() + (size_t)m * K, K);
    const int nb = K / 32;
    const size_t w_stride = (size_t)K * 3 / 8;
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = weight + (size_t)r * w_stride;
            const __nv_bfloat16* sr = scale + (size_t)r * nb;
            for (int m = 0; m < M; ++m) {
                float v = moecher_cpu::dot_int3_row_f32(wr, sr, A_f.data() + (size_t)m * K, K);
                size_t idx = (size_t)m * N + r;
                out[idx] = moecher_cpu::f32_to_bf16(residual ? (out[idx].to_float() + v) : v);
            }
        }
    });
}

void gemv_int3_cuda(__nv_bfloat16* out, const __nv_bfloat16* vec, const uint8_t* weight, const __nv_bfloat16* scale, int N, int K, cudaStream_t) {
    cpu_int3_gemm_impl(out, false, vec, weight, scale, N, K, 1);
}
void gemv_int3_residual_cuda(__nv_bfloat16* inout, const __nv_bfloat16* vec, const uint8_t* weight, const __nv_bfloat16* scale, int N, int K, cudaStream_t) {
    cpu_int3_gemm_impl(inout, true, vec, weight, scale, N, K, 1);
}
void gemm_int3_batch_cuda(__nv_bfloat16* out, const __nv_bfloat16* A, const uint8_t* weight, const __nv_bfloat16* scale, int N, int K, int M, cudaStream_t) {
    cpu_int3_gemm_impl(out, false, A, weight, scale, N, K, M);
}

void gemm_int3_swiglu_fused_batch_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* A,
    const uint8_t* gw, const __nv_bfloat16* gs,
    const uint8_t* uw, const __nv_bfloat16* us,
    int N, int K, int M, float swiglu_limit, cudaStream_t)
{
    if (N <= 0 || K <= 0 || M <= 0 || !out || !A) return;
    std::vector<float> A_f((size_t)M * (size_t)K);
    for (int m = 0; m < M; ++m) moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)A + (size_t)m * K, A_f.data() + (size_t)m * K, K);
    const int nb = K / 32;
    const size_t w_stride = (size_t)K * 3 / 8;
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            for (int m = 0; m < M; ++m) {
                const float* xm = A_f.data() + (size_t)m * K;
                float g = moecher_cpu::dot_int3_row_f32(gw + (size_t)r * w_stride, gs + (size_t)r * nb, xm, K);
                float u = moecher_cpu::dot_int3_row_f32(uw + (size_t)r * w_stride, us + (size_t)r * nb, xm, K);
                out[(size_t)m * N + r] = moecher_cpu::f32_to_bf16(moecher_cpu::apply_swiglu_f32(g, u, swiglu_limit));
            }
        }
    });
}

void gemv_int3_swiglu_fused_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec,
    const uint8_t* gw, const __nv_bfloat16* gs,
    const uint8_t* uw, const __nv_bfloat16* us,
    int N, int K, float swiglu_limit, cudaStream_t s)
{
    gemm_int3_swiglu_fused_batch_cuda(out, vec, gw, gs, uw, us, N, K, 1, swiglu_limit, s);
}

void dequant_int3_block_cuda(__nv_bfloat16* out, const uint8_t* weight, const __nv_bfloat16* scale, int N, int K, int block_size, cudaStream_t) {
    (void)block_size;
    if (N <= 0 || K <= 0 || !out || !weight || !scale) return;
    const int nb = K / 32;
    const size_t w_stride = (size_t)K * 3 / 8;
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = weight + (size_t)r * w_stride;
            const __nv_bfloat16* sr = scale + (size_t)r * nb;
            for (int b = 0; b < nb; ++b) {
                float sc = sr[b].to_float();
                const uint8_t* pb = wr + (size_t)b * 12;
                uint32_t cw0 = moecher_cpu::read_u32_unaligned(pb + 0);
                uint32_t cw1 = moecher_cpu::read_u32_unaligned(pb + 4);
                uint32_t cw2 = moecher_cpu::read_u32_unaligned(pb + 8);
                uint32_t gw[4] = {cw0 & 0xFFFFFFu, (cw0 >> 24) | ((cw1 & 0xFFFFu) << 8), (cw1 >> 16) | ((cw2 & 0xFFu) << 16), cw2 >> 8};
                for (int g = 0; g < 4; ++g) {
                    for (int j = 0; j < 8; ++j) {
                        out[(size_t)r * K + b * 32 + g * 8 + j] = moecher_cpu::f32_to_bf16(((float)((gw[g] >> (3 * j)) & 7u) - 4.0f) * sc);
                    }
                }
            }
        }
    });
}

void dequant_int3_to_fp8_block_cuda(uint8_t* out, const uint8_t* weight, const __nv_bfloat16* scale, int N, int K, int block_size, cudaStream_t s) {
    if (N <= 0 || K <= 0 || !out) return;
    std::vector<__nv_bfloat16> tmp((size_t)N * (size_t)K);
    dequant_int3_block_cuda(tmp.data(), weight, scale, N, K, block_size, s);
    quantize_bf16_to_fp8_e4m3_cuda(out, tmp.data(), N * K, s);
}

static void cpu_int4_gemm_impl(void* out, bool out_f32, bool residual, const __nv_bfloat16* A, const uint8_t* weight, const __nv_bfloat16* scale, int N, int K, int M) {
    if (N <= 0 || K <= 0 || M <= 0 || !out || !A || !weight || !scale) return;
    std::vector<float> A_f((size_t)M * (size_t)K);
    for (int m = 0; m < M; ++m) moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)A + (size_t)m * K, A_f.data() + (size_t)m * K, K);
    const int nb = K / 32;
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        float dots[32];
        for (int m_blk = 0; m_blk < M; m_blk += 32) {
            const int sub_m = std::min(32, M - m_blk);
            const float* x_sub = A_f.data() + (size_t)m_blk * K;
            for (int r = r0; r < r1; ++r) {
                const uint8_t* wr = weight + (size_t)r * (K / 2);
                const __nv_bfloat16* sr = scale + (size_t)r * nb;
                moecher_cpu::dot_int4_row_multi_f32(wr, sr, x_sub, (size_t)K, K, sub_m, dots);
                for (int m = 0; m < sub_m; ++m) {
                    const float v = dots[m];
                    const size_t idx = (size_t)(m_blk + m) * N + r;
                    if (out_f32) {
                        float* of = (float*)out;
                        of[idx] = residual ? (of[idx] + v) : v;
                    } else {
                        __nv_bfloat16* ob = (__nv_bfloat16*)out;
                        ob[idx] = moecher_cpu::f32_to_bf16(residual ? (ob[idx].to_float() + v) : v);
                    }
                }
            }
        }
    });
}

void gemv_int4_cuda(__nv_bfloat16* out, const __nv_bfloat16* vec, const uint8_t* weight, const __nv_bfloat16* scale, int N, int K, cudaStream_t) {
    cpu_int4_gemm_impl(out, false, false, vec, weight, scale, N, K, 1);
}
void gemv_int4_f32_cuda(float* out, const __nv_bfloat16* vec, const uint8_t* weight, const __nv_bfloat16* scale, int N, int K, cudaStream_t) {
    cpu_int4_gemm_impl(out, true, false, vec, weight, scale, N, K, 1);
}
void gemv_int4_residual_cuda(__nv_bfloat16* inout, const __nv_bfloat16* vec, const uint8_t* weight, const __nv_bfloat16* scale, int N, int K, cudaStream_t) {
    cpu_int4_gemm_impl(inout, false, true, vec, weight, scale, N, K, 1);
}
void gemm_int4_batch_cuda(__nv_bfloat16* out, const __nv_bfloat16* A, const uint8_t* weight, const __nv_bfloat16* scale, int N, int K, int M, cudaStream_t) {
    cpu_int4_gemm_impl(out, false, false, A, weight, scale, N, K, M);
}
void gemm_int4_f32_batch_cuda(float* out, const __nv_bfloat16* A, const uint8_t* weight, const __nv_bfloat16* scale, int N, int K, int M, cudaStream_t) {
    cpu_int4_gemm_impl(out, true, false, A, weight, scale, N, K, M);
}

void gemv_int4_grouped_batch_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec,
    const uint8_t* weight, const __nv_bfloat16* scale,
    int M, int N, int K, int groups, cudaStream_t)
{
    if (M <= 0 || N <= 0 || K <= 0 || groups <= 0 || !out || !vec || !weight || !scale) return;
    const int nb = K / 32;
    moecher_cpu::cpu_parallel_for_chunks(groups * N, 32, [&](int idx0, int idx1) {
        std::vector<float> xf((size_t)K);
        for (int idx = idx0; idx < idx1; ++idx) {
            const int g = idx / N;
            const int r = idx % N;
            const uint8_t* wr = weight + ((size_t)g * N + r) * (K / 2);
            const __nv_bfloat16* sr = scale + ((size_t)g * N + r) * nb;
            for (int m = 0; m < M; ++m) {
                moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)(vec + ((size_t)m * groups + g) * K), xf.data(), K);
                out[((size_t)m * groups + g) * N + r] = moecher_cpu::f32_to_bf16(moecher_cpu::dot_int4_row_f32(wr, sr, xf.data(), K));
            }
        }
    });
}

void gemm_int4_swiglu_fused_batch_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* A,
    const uint8_t* gw, const __nv_bfloat16* gs,
    const uint8_t* uw, const __nv_bfloat16* us,
    int N, int K, int M, float swiglu_limit, cudaStream_t)
{
    if (N <= 0 || K <= 0 || M <= 0 || !out || !A) return;
    std::vector<float> A_f((size_t)M * (size_t)K);
    for (int m = 0; m < M; ++m) moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)A + (size_t)m * K, A_f.data() + (size_t)m * K, K);
    const int nb = K / 32;
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            for (int m = 0; m < M; ++m) {
                const float* xm = A_f.data() + (size_t)m * K;
                float g = moecher_cpu::dot_int4_row_f32(gw + (size_t)r * (K / 2), gs + (size_t)r * nb, xm, K);
                float u = moecher_cpu::dot_int4_row_f32(uw + (size_t)r * (K / 2), us + (size_t)r * nb, xm, K);
                out[(size_t)m * N + r] = moecher_cpu::f32_to_bf16(moecher_cpu::apply_swiglu_f32(g, u, swiglu_limit));
            }
        }
    });
}

void gemv_int4_swiglu_fused_cuda(
    __nv_bfloat16* out, const __nv_bfloat16* vec,
    const uint8_t* gw, const __nv_bfloat16* gs,
    const uint8_t* uw, const __nv_bfloat16* us,
    int N, int K, float swiglu_limit, cudaStream_t s)
{
    gemm_int4_swiglu_fused_batch_cuda(out, vec, gw, gs, uw, us, N, K, 1, swiglu_limit, s);
}

void dequant_int4_block_cuda(__nv_bfloat16* out, const uint8_t* weight, const __nv_bfloat16* scale, int N, int K, int block_size, cudaStream_t) {
    if (N <= 0 || K <= 0 || block_size <= 0 || !out || !weight || !scale) return;
    const int nb = K / block_size;
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = weight + (size_t)r * (K / 2);
            const __nv_bfloat16* sr = scale + (size_t)r * nb;
            for (int c = 0; c < K; ++c) {
                uint8_t pk = wr[c >> 1];
                int nib = (c & 1) ? (pk >> 4) : (pk & 0x0F);
                out[(size_t)r * K + c] = moecher_cpu::f32_to_bf16((float)(nib - 8) * sr[c / block_size].to_float());
            }
        }
    });
}

void dequant_int4_to_fp8_block_cuda(uint8_t* out, const uint8_t* weight, const __nv_bfloat16* scale, int N, int K, int block_size, cudaStream_t s) {
    if (N <= 0 || K <= 0 || !out) return;
    std::vector<__nv_bfloat16> tmp((size_t)N * (size_t)K);
    dequant_int4_block_cuda(tmp.data(), weight, scale, N, K, block_size, s);
    quantize_bf16_to_fp8_e4m3_cuda(out, tmp.data(), N * K, s);
}

// ── DeepSeek & Nemotron Multi-Expert MoE Kernels ──────────────────────────────

void moe_bin_tokens_cuda(
    int32_t* expert_offsets, int32_t* expert_token_indices, int32_t* expert_token_slots,
    const int32_t* topk_ids, int total_selections, int top_k, int n_experts, cudaStream_t)
{
    if (total_selections <= 0 || top_k <= 0 || n_experts <= 0 || !expert_offsets || !expert_token_indices || !expert_token_slots || !topk_ids) return;
    std::vector<int32_t> counts((size_t)n_experts, 0);
    for (int i = 0; i < total_selections; ++i) {
        int eid = topk_ids[i];
        if (eid >= 0 && eid < n_experts) counts[eid]++;
    }
    int32_t sum = 0;
    expert_offsets[0] = 0;
    std::vector<int32_t> cur((size_t)n_experts, 0);
    for (int e = 0; e < n_experts; ++e) {
        cur[e] = sum;
        sum += counts[e];
        expert_offsets[e + 1] = sum;
    }
    for (int i = 0; i < total_selections; ++i) {
        int eid = topk_ids[i];
        if (eid >= 0 && eid < n_experts) {
            int pos = cur[eid]++;
            expert_token_indices[pos] = i / top_k;
            expert_token_slots[pos]   = i % top_k;
        }
    }
}

void gemv_iq2_xxs_moe_swiglu_fused_cuda(
    __nv_bfloat16* gate_buf, const __nv_bfloat16* vec,
    const void* const* active_expert_ptrs, int w1_offset, int w3_offset,
    int N, int K, float swiglu_limit, const int32_t* topk_ids,
    const void* const* flat_expert_ptrs, int layer_id, int n_experts, cudaStream_t)
{
    if (N <= 0 || K <= 0 || !gate_buf || !vec) return;
    const int top_k = 6;
    const void* const* layer_ptrs = (!active_expert_ptrs && flat_expert_ptrs)
        ? (flat_expert_ptrs + (size_t)layer_id * n_experts)
        : nullptr;
    std::vector<moecher::cpu_moe::block_q8_1> x_q8((size_t)(K / 32));
    moecher_cpu::quantize_bf16_to_q8_1_row((const uint16_t*)vec, x_q8.data(), K);
    const size_t rb = moecher_cpu::ggml_row_bytes_cpu(16, K);

    moecher_cpu::cpu_parallel_for_chunks(top_k * N, 32, [&](int idx0, int idx1) {
        for (int idx = idx0; idx < idx1; ++idx) {
            int k = idx / N;
            int r = idx % N;
            const uint8_t* exp_ptr = nullptr;
            if (active_expert_ptrs) exp_ptr = (const uint8_t*)active_expert_ptrs[k];
            else if (layer_ptrs && topk_ids) {
                int eid = topk_ids[k];
                if (eid >= 0 && eid < n_experts) exp_ptr = (const uint8_t*)layer_ptrs[eid];
            }
            if (!exp_ptr) { gate_buf[idx] = __nv_bfloat16(); continue; }
            float g = moecher::cpu_moe::cpu_mmvq_row_dot(16, exp_ptr + w1_offset + (size_t)r * rb, x_q8.data(), K);
            float u = moecher::cpu_moe::cpu_mmvq_row_dot(16, exp_ptr + w3_offset + (size_t)r * rb, x_q8.data(), K);
            gate_buf[idx] = moecher_cpu::f32_to_bf16(moecher_cpu::apply_swiglu_f32(g, u, swiglu_limit));
        }
    });
}

void gemv_iq2_xxs_moe_swiglu_fused_batch_cuda(
    __nv_bfloat16* gate_buf, const __nv_bfloat16* vec,
    int w1_offset, int w3_offset, int N, int K, float swiglu_limit,
    const int32_t* topk_ids, const void* const* flat_expert_ptrs,
    int layer_id, int n_experts, int M, cudaStream_t)
{
    if (M <= 0 || N <= 0 || K <= 0 || !gate_buf || !vec || !topk_ids || !flat_expert_ptrs) return;
    const int top_k = 6;
    const int nb = K / 32;
    const void* const* layer_ptrs = flat_expert_ptrs + (size_t)layer_id * n_experts;
    std::vector<moecher::cpu_moe::block_q8_1> x_q8((size_t)M * (size_t)nb);
    for (int m = 0; m < M; ++m) {
        moecher_cpu::quantize_bf16_to_q8_1_row((const uint16_t*)vec + (size_t)m * K, x_q8.data() + (size_t)m * nb, K);
    }
    const size_t rb = moecher_cpu::ggml_row_bytes_cpu(16, K);
    moecher_cpu::cpu_parallel_for_chunks(M * top_k, 1, [&](int tk0, int tk1) {
        for (int tk = tk0; tk < tk1; ++tk) {
            int m = tk / top_k;
            int eid = topk_ids[tk];
            const uint8_t* exp_ptr = (eid >= 0 && eid < n_experts) ? (const uint8_t*)layer_ptrs[eid] : nullptr;
            __nv_bfloat16* out_row = gate_buf + (size_t)tk * N;
            if (!exp_ptr) { std::memset(out_row, 0, (size_t)N * sizeof(__nv_bfloat16)); continue; }
            const auto* xm = x_q8.data() + (size_t)m * nb;
            for (int r = 0; r < N; ++r) {
                float g = moecher::cpu_moe::cpu_mmvq_row_dot(16, exp_ptr + w1_offset + (size_t)r * rb, xm, K);
                float u = moecher::cpu_moe::cpu_mmvq_row_dot(16, exp_ptr + w3_offset + (size_t)r * rb, xm, K);
                out_row[r] = moecher_cpu::f32_to_bf16(moecher_cpu::apply_swiglu_f32(g, u, swiglu_limit));
            }
        }
    });
}

void gemv_q2_k_moe_cuda(
    __nv_bfloat16* down_buf, const __nv_bfloat16* gate_buf,
    const void* const* active_expert_ptrs, int w2_offset, int N, int K,
    const int32_t* topk_ids, const void* const* flat_expert_ptrs,
    int layer_id, int n_experts, cudaStream_t)
{
    if (N <= 0 || K <= 0 || !down_buf || !gate_buf) return;
    const int top_k = 6;
    const int nb = K / 32;
    const void* const* layer_ptrs = (!active_expert_ptrs && flat_expert_ptrs)
        ? (flat_expert_ptrs + (size_t)layer_id * n_experts)
        : nullptr;
    std::vector<moecher::cpu_moe::block_q8_1> g_q8((size_t)top_k * (size_t)nb);
    for (int k = 0; k < top_k; ++k) {
        moecher_cpu::quantize_bf16_to_q8_1_row((const uint16_t*)gate_buf + (size_t)k * K, g_q8.data() + (size_t)k * nb, K);
    }
    const size_t rb = moecher_cpu::ggml_row_bytes_cpu(10, K);
    moecher_cpu::cpu_parallel_for_chunks(top_k * N, 32, [&](int idx0, int idx1) {
        for (int idx = idx0; idx < idx1; ++idx) {
            int k = idx / N;
            int r = idx % N;
            const uint8_t* exp_ptr = nullptr;
            if (active_expert_ptrs) exp_ptr = (const uint8_t*)active_expert_ptrs[k];
            else if (layer_ptrs && topk_ids) {
                int eid = topk_ids[k];
                if (eid >= 0 && eid < n_experts) exp_ptr = (const uint8_t*)layer_ptrs[eid];
            }
            if (!exp_ptr) { down_buf[idx] = __nv_bfloat16(); continue; }
            float v = moecher::cpu_moe::cpu_mmvq_row_dot(10, exp_ptr + w2_offset + (size_t)r * rb, g_q8.data() + (size_t)k * nb, K);
            down_buf[idx] = moecher_cpu::f32_to_bf16(v);
        }
    });
}

void gemv_q2_k_moe_batch_cuda(
    __nv_bfloat16* down_buf, const __nv_bfloat16* gate_buf,
    const int32_t* topk_ids, const void* const* flat_expert_ptrs,
    int layer_id, int n_experts, int w2_offset, int N, int K, int M, cudaStream_t)
{
    if (M <= 0 || N <= 0 || K <= 0 || !down_buf || !gate_buf || !topk_ids || !flat_expert_ptrs) return;
    const int top_k = 6;
    const int nb = K / 32;
    const void* const* layer_ptrs = flat_expert_ptrs + (size_t)layer_id * n_experts;
    std::vector<moecher::cpu_moe::block_q8_1> g_q8((size_t)(M * top_k) * (size_t)nb);
    for (int tk = 0; tk < M * top_k; ++tk) {
        moecher_cpu::quantize_bf16_to_q8_1_row((const uint16_t*)gate_buf + (size_t)tk * K, g_q8.data() + (size_t)tk * nb, K);
    }
    const size_t rb = moecher_cpu::ggml_row_bytes_cpu(10, K);
    moecher_cpu::cpu_parallel_for_chunks(M * top_k, 1, [&](int tk0, int tk1) {
        for (int tk = tk0; tk < tk1; ++tk) {
            int eid = topk_ids[tk];
            const uint8_t* exp_ptr = (eid >= 0 && eid < n_experts) ? (const uint8_t*)layer_ptrs[eid] : nullptr;
            __nv_bfloat16* out_row = down_buf + (size_t)tk * N;
            if (!exp_ptr) { std::memset(out_row, 0, (size_t)N * sizeof(__nv_bfloat16)); continue; }
            const auto* gm = g_q8.data() + (size_t)tk * nb;
            for (int r = 0; r < N; ++r) {
                float v = moecher::cpu_moe::cpu_mmvq_row_dot(10, exp_ptr + w2_offset + (size_t)r * rb, gm, K);
                out_row[r] = moecher_cpu::f32_to_bf16(v);
            }
        }
    });
}

void build_moe_work_tiles_cuda(const int32_t* topk_ids, const uint8_t* expert_type_map, int layer_id, int n_experts, int M, cudaStream_t) {
    auto& st = moecher_cpu::get_mixed_moe_state();
    st.hot_tiles.clear();
    st.cold_tiles.clear();
    if (M <= 0 || n_experts <= 0 || !topk_ids) return;
    const int total_picks = std::min(M * 6, 3072);
    for (int eid = 0; eid < n_experts; ++eid) {
        bool is_hot = expert_type_map && (expert_type_map[(size_t)layer_id * n_experts + eid] != 0);
        auto& dst_vec = is_hot ? st.hot_tiles : st.cold_tiles;
        moecher_cpu::CpuMixedWorkTile tile{eid, 0, {0,0,0,0,0,0,0,0}};
        for (int tk = 0; tk < total_picks; ++tk) {
            if (topk_ids[tk] == eid) {
                tile.tk_idx[tile.count++] = tk;
                if (tile.count == 8) {
                    dst_vec.push_back(tile);
                    tile.count = 0;
                }
            }
        }
        if (tile.count > 0) dst_vec.push_back(tile);
    }
}

void gemv_mixed_moe_swiglu_grouped_pass_cuda(
    __nv_bfloat16* gate_buf, const __nv_bfloat16* vec,
    int w1_cold_offset, int w3_cold_offset, int N, int K, float swiglu_limit,
    const void* const* flat_expert_ptrs, int layer_id, int n_experts, int M, bool is_hot_pass,
    cudaStream_t, int exact_num_tiles)
{
    if (M <= 0 || N <= 0 || K <= 0 || exact_num_tiles == 0 || !gate_buf || !vec || !flat_expert_ptrs) return;
    auto& st = moecher_cpu::get_mixed_moe_state();
    const auto& tiles = is_hot_pass ? st.hot_tiles : st.cold_tiles;
    if (tiles.empty()) return;
    const void* const* layer_ptrs = flat_expert_ptrs + (size_t)layer_id * n_experts;

    if (is_hot_pass) {
        std::vector<float> X_f((size_t)M * (size_t)K);
        for (int m = 0; m < M; ++m) moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)vec + (size_t)m * K, X_f.data() + (size_t)m * K, K);
        const size_t w_stride = (size_t)(K / 2);
        const size_t s_stride = (size_t)(K / 32);
        const size_t w_part = (size_t)N * w_stride;
        const size_t w3_off = w_part + (size_t)N * s_stride;
        moecher_cpu::cpu_parallel_for_chunks((int)tiles.size(), 1, [&](int t0, int t1) {
            for (int ti = t0; ti < t1; ++ti) {
                const auto& tile = tiles[ti];
                const uint8_t* exp_ptr = (tile.eid >= 0 && tile.eid < n_experts) ? (const uint8_t*)layer_ptrs[tile.eid] : nullptr;
                for (int r = 0; r < N; ++r) {
                    for (int i = 0; i < tile.count; ++i) {
                        int tk = tile.tk_idx[i];
                        if (!exp_ptr) { gate_buf[(size_t)tk * N + r] = __nv_bfloat16(); continue; }
                        const float* xm = X_f.data() + (size_t)(tk / 6) * K;
                        float g = moecher_cpu::dot_mxfp4_row_f32(exp_ptr + r * w_stride, exp_ptr + w_part + r * s_stride, xm, K);
                        float u = moecher_cpu::dot_mxfp4_row_f32(exp_ptr + w3_off + r * w_stride, exp_ptr + w3_off + w_part + r * s_stride, xm, K);
                        gate_buf[(size_t)tk * N + r] = moecher_cpu::f32_to_bf16(moecher_cpu::apply_swiglu_f32(g, u, swiglu_limit));
                    }
                }
            }
        });
    } else {
        const int nb = K / 32;
        std::vector<moecher::cpu_moe::block_q8_1> x_q8((size_t)M * (size_t)nb);
        for (int m = 0; m < M; ++m) moecher_cpu::quantize_bf16_to_q8_1_row((const uint16_t*)vec + (size_t)m * K, x_q8.data() + (size_t)m * nb, K);
        const size_t rb = moecher_cpu::ggml_row_bytes_cpu(16, K);
        moecher_cpu::cpu_parallel_for_chunks((int)tiles.size(), 1, [&](int t0, int t1) {
            for (int ti = t0; ti < t1; ++ti) {
                const auto& tile = tiles[ti];
                const uint8_t* exp_ptr = (tile.eid >= 0 && tile.eid < n_experts) ? (const uint8_t*)layer_ptrs[tile.eid] : nullptr;
                for (int r = 0; r < N; ++r) {
                    for (int i = 0; i < tile.count; ++i) {
                        int tk = tile.tk_idx[i];
                        if (!exp_ptr) { gate_buf[(size_t)tk * N + r] = __nv_bfloat16(); continue; }
                        const auto* xm = x_q8.data() + (size_t)(tk / 6) * nb;
                        float g = moecher::cpu_moe::cpu_mmvq_row_dot(16, exp_ptr + w1_cold_offset + (size_t)r * rb, xm, K);
                        float u = moecher::cpu_moe::cpu_mmvq_row_dot(16, exp_ptr + w3_cold_offset + (size_t)r * rb, xm, K);
                        gate_buf[(size_t)tk * N + r] = moecher_cpu::f32_to_bf16(moecher_cpu::apply_swiglu_f32(g, u, swiglu_limit));
                    }
                }
            }
        });
    }
}

void gemv_mixed_moe_down_grouped_pass_cuda(
    __nv_bfloat16* down_buf, const __nv_bfloat16* gate_buf,
    const void* const* flat_expert_ptrs, int layer_id, int n_experts,
    int w2_cold_offset, int N, int K, int M, bool is_hot_pass,
    cudaStream_t, int exact_num_tiles)
{
    if (M <= 0 || N <= 0 || K <= 0 || exact_num_tiles == 0 || !down_buf || !gate_buf || !flat_expert_ptrs) return;
    auto& st = moecher_cpu::get_mixed_moe_state();
    const auto& tiles = is_hot_pass ? st.hot_tiles : st.cold_tiles;
    if (tiles.empty()) return;
    const void* const* layer_ptrs = flat_expert_ptrs + (size_t)layer_id * n_experts;

    if (is_hot_pass) {
        const size_t w_stride = (size_t)(K / 2);
        const size_t s_stride = (size_t)(K / 32);
        const size_t w2_w_off = 2ULL * (size_t)K * (size_t)(N / 2 + N / 32);
        const size_t w2_s_off = w2_w_off + (size_t)N * w_stride;
        moecher_cpu::cpu_parallel_for_chunks((int)tiles.size(), 1, [&](int t0, int t1) {
            std::vector<float> gf((size_t)8 * (size_t)K);
            for (int ti = t0; ti < t1; ++ti) {
                const auto& tile = tiles[ti];
                const uint8_t* exp_ptr = (tile.eid >= 0 && tile.eid < n_experts) ? (const uint8_t*)layer_ptrs[tile.eid] : nullptr;
                for (int i = 0; i < tile.count; ++i) {
                    moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)gate_buf + (size_t)tile.tk_idx[i] * K, gf.data() + (size_t)i * K, K);
                }
                for (int r = 0; r < N; ++r) {
                    for (int i = 0; i < tile.count; ++i) {
                        int tk = tile.tk_idx[i];
                        if (!exp_ptr) { down_buf[(size_t)tk * N + r] = __nv_bfloat16(); continue; }
                        float v = moecher_cpu::dot_mxfp4_row_f32(exp_ptr + w2_w_off + r * w_stride, exp_ptr + w2_s_off + r * s_stride, gf.data() + (size_t)i * K, K);
                        down_buf[(size_t)tk * N + r] = moecher_cpu::f32_to_bf16(v);
                    }
                }
            }
        });
    } else {
        const int nb = K / 32;
        const size_t rb = moecher_cpu::ggml_row_bytes_cpu(10, K);
        moecher_cpu::cpu_parallel_for_chunks((int)tiles.size(), 1, [&](int t0, int t1) {
            std::vector<moecher::cpu_moe::block_q8_1> gq((size_t)8 * (size_t)nb);
            for (int ti = t0; ti < t1; ++ti) {
                const auto& tile = tiles[ti];
                const uint8_t* exp_ptr = (tile.eid >= 0 && tile.eid < n_experts) ? (const uint8_t*)layer_ptrs[tile.eid] : nullptr;
                for (int i = 0; i < tile.count; ++i) {
                    moecher_cpu::quantize_bf16_to_q8_1_row((const uint16_t*)gate_buf + (size_t)tile.tk_idx[i] * K, gq.data() + (size_t)i * nb, K);
                }
                for (int r = 0; r < N; ++r) {
                    for (int i = 0; i < tile.count; ++i) {
                        int tk = tile.tk_idx[i];
                        if (!exp_ptr) { down_buf[(size_t)tk * N + r] = __nv_bfloat16(); continue; }
                        float v = moecher::cpu_moe::cpu_mmvq_row_dot(10, exp_ptr + w2_cold_offset + (size_t)r * rb, gq.data() + (size_t)i * nb, K);
                        down_buf[(size_t)tk * N + r] = moecher_cpu::f32_to_bf16(v);
                    }
                }
            }
        });
    }
}

void gemv_mixed_moe_swiglu_fused_batch_cuda(
    __nv_bfloat16* gate_buf, const __nv_bfloat16* vec,
    int w1_cold_offset, int w3_cold_offset, int N, int K, float swiglu_limit,
    const int32_t* topk_ids, const void* const* flat_expert_ptrs, const uint8_t* expert_type_map,
    int layer_id, int n_experts, int M, cudaStream_t s)
{
    build_moe_work_tiles_cuda(topk_ids, expert_type_map, layer_id, n_experts, M, s);
    gemv_mixed_moe_swiglu_grouped_pass_cuda(gate_buf, vec, w1_cold_offset, w3_cold_offset, N, K, swiglu_limit, flat_expert_ptrs, layer_id, n_experts, M, true, s, -1);
    gemv_mixed_moe_swiglu_grouped_pass_cuda(gate_buf, vec, w1_cold_offset, w3_cold_offset, N, K, swiglu_limit, flat_expert_ptrs, layer_id, n_experts, M, false, s, -1);
}

void gemv_mixed_moe_down_batch_cuda(
    __nv_bfloat16* down_buf, const __nv_bfloat16* gate_buf,
    const int32_t* topk_ids, const void* const* flat_expert_ptrs, const uint8_t* expert_type_map,
    int layer_id, int n_experts, int w2_cold_offset, int N, int K, int M, cudaStream_t s)
{
    build_moe_work_tiles_cuda(topk_ids, expert_type_map, layer_id, n_experts, M, s);
    gemv_mixed_moe_down_grouped_pass_cuda(down_buf, gate_buf, flat_expert_ptrs, layer_id, n_experts, w2_cold_offset, N, K, M, true, s, -1);
    gemv_mixed_moe_down_grouped_pass_cuda(down_buf, gate_buf, flat_expert_ptrs, layer_id, n_experts, w2_cold_offset, N, K, M, false, s, -1);
}

void fused_moe_accum_dynamic_cuda(
    __nv_bfloat16* accum, const __nv_bfloat16* down_buf, const float* topk_weights,
    const __nv_bfloat16* shared_down, int dim, int top_k, cudaStream_t)
{
    if (dim <= 0 || !accum || !down_buf || !topk_weights) return;
    moecher_cpu::cpu_parallel_for_chunks(dim, 256, [&](int i0, int i1) {
        for (int i = i0; i < i1; ++i) {
            float s = shared_down ? shared_down[i].to_float() : 0.0f;
            for (int k = 0; k < top_k; ++k) s += down_buf[(size_t)k * dim + i].to_float() * topk_weights[k];
            accum[i] = moecher_cpu::f32_to_bf16(s);
        }
    });
}

void fused_moe_accum_dynamic_batch_cuda(
    __nv_bfloat16* accum, const __nv_bfloat16* down_buf, const float* topk_weights,
    const __nv_bfloat16* shared_down, int dim, int M, cudaStream_t)
{
    if (dim <= 0 || M <= 0 || !accum || !down_buf || !topk_weights) return;
    const int top_k = 6;
    moecher_cpu::cpu_parallel_for_chunks(M, 1, [&](int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            for (int i = 0; i < dim; ++i) {
                float s = shared_down ? shared_down[(size_t)m * dim + i].to_float() : 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    s += down_buf[((size_t)m * top_k + k) * dim + i].to_float() * topk_weights[(size_t)m * top_k + k];
                }
                accum[(size_t)m * dim + i] = moecher_cpu::f32_to_bf16(s);
            }
        }
    });
}

void moe_nemotron_up_relu2_batch_cuda(
    __nv_bfloat16* gate_out, const __nv_bfloat16* hidden_in, const int32_t* topk_ids,
    const int32_t* expert_offsets, const int32_t* expert_token_indices, const int32_t* expert_token_slots,
    const void* const* expert_ptrs, const float* expert_scales,
    int M, int N, int K, cudaStream_t, int top_k, int n_experts, size_t up_s_offset)
{
    if (M <= 0 || N <= 0 || K <= 0 || top_k <= 0 || n_experts <= 0 || !gate_out || !hidden_in || !expert_ptrs) return;
    std::vector<float> X_f((size_t)M * (size_t)K);
    for (int m = 0; m < M; ++m) moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)hidden_in + (size_t)m * K, X_f.data() + (size_t)m * K, K);
    const size_t s_off = (up_s_offset > 0) ? up_s_offset : ((size_t)N * (size_t)(K / 2));
    const int ng = K / 16;

    if (M > 1 && expert_offsets && expert_token_indices && expert_token_slots) {
        moecher_cpu::cpu_parallel_for_chunks(n_experts, 1, [&](int e0, int e1) {
            for (int eid = e0; eid < e1; ++eid) {
                int st = expert_offsets[eid], en = expert_offsets[eid + 1];
                if (en <= st || !expert_ptrs[eid]) continue;
                const uint8_t* ep = (const uint8_t*)expert_ptrs[eid];
                const float s2 = expert_scales ? expert_scales[eid * 2 + 0] : 1.0f;
                for (int r = 0; r < N; ++r) {
                    const uint8_t* wr = ep + (size_t)r * (K / 2);
                    const uint8_t* sr = ep + s_off + (size_t)r * ng;
                    for (int p = st; p < en; ++p) {
                        int m = expert_token_indices[p];
                        int k = expert_token_slots[p];
                        float v = moecher_cpu::dot_nvfp4_row_f32(wr, sr, X_f.data() + (size_t)m * K, K) * s2;
                        gate_out[((size_t)m * top_k + k) * N + r] = moecher_cpu::f32_to_bf16((v > 0.0f) ? (v * v) : 0.0f);
                    }
                }
            }
        });
    } else if (topk_ids) {
        moecher_cpu::cpu_parallel_for_chunks(M * top_k, 1, [&](int tk0, int tk1) {
            for (int tk = tk0; tk < tk1; ++tk) {
                int m = tk / top_k;
                int eid = topk_ids[tk];
                __nv_bfloat16* dst = gate_out + (size_t)tk * N;
                if (eid < 0 || eid >= n_experts || !expert_ptrs[eid]) {
                    std::memset(dst, 0, (size_t)N * sizeof(__nv_bfloat16));
                    continue;
                }
                const uint8_t* ep = (const uint8_t*)expert_ptrs[eid];
                const float s2 = expert_scales ? expert_scales[eid * 2 + 0] : 1.0f;
                const float* xm = X_f.data() + (size_t)m * K;
                for (int r = 0; r < N; ++r) {
                    float v = moecher_cpu::dot_nvfp4_row_f32(ep + (size_t)r * (K / 2), ep + s_off + (size_t)r * ng, xm, K) * s2;
                    dst[r] = moecher_cpu::f32_to_bf16((v > 0.0f) ? (v * v) : 0.0f);
                }
            }
        });
    }
}

void moe_nemotron_down_scaled_residual_batch_cuda(
    __nv_bfloat16* hidden_out, const __nv_bfloat16* gate_in, const int32_t* topk_ids, const float* topk_weights,
    const int32_t* expert_offsets, const int32_t* expert_token_indices, const int32_t* expert_token_slots,
    const void* const* expert_ptrs, const float* expert_scales,
    int M, int N, int K, cudaStream_t, int top_k, int n_experts,
    int down_offset_padding, size_t down_w_offset, size_t down_s_offset)
{
    if (M <= 0 || N <= 0 || K <= 0 || top_k <= 0 || n_experts <= 0 || !hidden_out || !gate_in || !expert_ptrs) return;
    const size_t up_w_b = (size_t)K * (size_t)(N / 2);
    const size_t up_s_b = (size_t)K * (size_t)(N / 16);
    const size_t dn_w_b = (size_t)N * (size_t)(K / 2);
    const size_t eff_dw = (down_w_offset > 0) ? down_w_offset : (up_w_b + up_s_b + (size_t)down_offset_padding);
    const size_t eff_ds = (down_s_offset > 0) ? down_s_offset : (eff_dw + dn_w_b);
    const int ng = K / 16;

    std::vector<float> G_f((size_t)(M * top_k) * (size_t)K);
    for (int tk = 0; tk < M * top_k; ++tk) {
        moecher_cpu::bf16_to_f32_vec_avx2((const uint16_t*)gate_in + (size_t)tk * K, G_f.data() + (size_t)tk * K, K);
    }

    // Reconstruct per-token expert lists from binned tables if topk_ids was omitted
    std::vector<int32_t> built_ids;
    const int32_t* eff_ids = topk_ids;
    if (!eff_ids && expert_offsets && expert_token_indices && expert_token_slots) {
        built_ids.assign((size_t)(M * top_k), -1);
        for (int eid = 0; eid < n_experts; ++eid) {
            for (int p = expert_offsets[eid]; p < expert_offsets[eid + 1]; ++p) {
                int m = expert_token_indices[p];
                int k = expert_token_slots[p];
                if (m >= 0 && m < M && k >= 0 && k < top_k) built_ids[(size_t)m * top_k + k] = eid;
            }
        }
        eff_ids = built_ids.data();
    }
    if (!eff_ids) return;

    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            for (int m = 0; m < M; ++m) {
                float acc = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    int eid = eff_ids[m * top_k + k];
                    float wk = topk_weights ? topk_weights[m * top_k + k] : 1.0f;
                    if (eid < 0 || eid >= n_experts || wk == 0.0f || !expert_ptrs[eid]) continue;
                    const uint8_t* ep = (const uint8_t*)expert_ptrs[eid];
                    float s2 = expert_scales ? expert_scales[eid * 2 + 1] : 1.0f;
                    acc += moecher_cpu::dot_nvfp4_row_f32(ep + eff_dw + (size_t)r * (K / 2), ep + eff_ds + (size_t)r * ng,
                                                          G_f.data() + ((size_t)m * top_k + k) * K, K) * (s2 * wk);
                }
                size_t h_idx = (size_t)m * N + r;
                hidden_out[h_idx] = moecher_cpu::f32_to_bf16(hidden_out[h_idx].to_float() + acc);
            }
        }
    });
}

void moe_iq2_xxs_up_relu2_m1_cuda(
    __nv_bfloat16* gate_out, const __nv_bfloat16* hidden_in, const int32_t* topk_ids,
    const void* const* expert_ptrs, const float* expert_scales,
    int N, int K, cudaStream_t, int top_k, int n_experts, int M)
{
    if (M <= 0 || N <= 0 || K <= 0 || top_k <= 0 || n_experts <= 0 || !gate_out || !hidden_in || !topk_ids || !expert_ptrs) return;
    const int nb = K / 32;
    std::vector<moecher::cpu_moe::block_q8_1> x_q8((size_t)M * (size_t)nb);
    for (int m = 0; m < M; ++m) moecher_cpu::quantize_bf16_to_q8_1_row((const uint16_t*)hidden_in + (size_t)m * K, x_q8.data() + (size_t)m * nb, K);
    const size_t rb = moecher_cpu::ggml_row_bytes_cpu(16, K);
    moecher_cpu::cpu_parallel_for_chunks(M * top_k, 1, [&](int tk0, int tk1) {
        for (int tk = tk0; tk < tk1; ++tk) {
            int m = tk / top_k;
            int eid = topk_ids[tk];
            __nv_bfloat16* dst = gate_out + (size_t)tk * N;
            if (eid < 0 || eid >= n_experts || !expert_ptrs[eid]) {
                std::memset(dst, 0, (size_t)N * sizeof(__nv_bfloat16));
                continue;
            }
            const uint8_t* ep = (const uint8_t*)expert_ptrs[eid];
            float s2 = expert_scales ? expert_scales[eid * 2 + 0] : 1.0f;
            const auto* xm = x_q8.data() + (size_t)m * nb;
            for (int r = 0; r < N; ++r) {
                float v = moecher::cpu_moe::cpu_mmvq_row_dot(16, ep + (size_t)r * rb, xm, K) * s2;
                dst[r] = moecher_cpu::f32_to_bf16((v > 0.0f) ? (v * v) : 0.0f);
            }
        }
    });
}

void moe_iq2_xxs_down_scaled_residual_m1_cuda(
    __nv_bfloat16* hidden_out, const __nv_bfloat16* gate_in, const int32_t* topk_ids, const float* topk_weights,
    const void* const* expert_ptrs, const float* expert_scales,
    int N, int K, cudaStream_t, int top_k, int n_experts, size_t down_offset_bytes, int M)
{
    if (M <= 0 || N <= 0 || K <= 0 || top_k <= 0 || n_experts <= 0 || !hidden_out || !gate_in || !topk_ids || !expert_ptrs) return;
    const int nb = K / 32;
    std::vector<moecher::cpu_moe::block_q8_1> g_q8((size_t)(M * top_k) * (size_t)nb);
    for (int tk = 0; tk < M * top_k; ++tk) moecher_cpu::quantize_bf16_to_q8_1_row((const uint16_t*)gate_in + (size_t)tk * K, g_q8.data() + (size_t)tk * nb, K);
    const size_t rb = moecher_cpu::ggml_row_bytes_cpu(16, K);
    moecher_cpu::cpu_parallel_for_chunks(N, 32, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            for (int m = 0; m < M; ++m) {
                float acc = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    int eid = topk_ids[m * top_k + k];
                    float wk = topk_weights ? topk_weights[m * top_k + k] : 1.0f;
                    if (eid < 0 || eid >= n_experts || wk == 0.0f || !expert_ptrs[eid]) continue;
                    const uint8_t* ep = (const uint8_t*)expert_ptrs[eid];
                    float s2 = expert_scales ? expert_scales[eid * 2 + 1] : 1.0f;
                    acc += moecher::cpu_moe::cpu_mmvq_row_dot(16, ep + down_offset_bytes + (size_t)r * rb, g_q8.data() + ((size_t)m * top_k + k) * nb, K) * (wk * s2);
                }
                size_t idx = (size_t)m * N + r;
                hidden_out[idx] = moecher_cpu::f32_to_bf16(hidden_out[idx].to_float() + acc);
            }
        }
    });
}

void moe_iq2_xxs_binned_up_relu2_batch_cuda(
    __nv_bfloat16* gate_out, const __nv_bfloat16* hidden_in,
    const int32_t* expert_offsets, const int32_t* expert_token_indices, const int32_t* expert_token_slots,
    const void* const* expert_ptrs, const float* expert_scales,
    int M, int N, int K, cudaStream_t, int top_k, int n_experts)
{
    if (M <= 0 || N <= 0 || K <= 0 || top_k <= 0 || n_experts <= 0 || !gate_out || !hidden_in || !expert_offsets || !expert_token_indices || !expert_token_slots || !expert_ptrs) return;
    const int nb = K / 32;
    std::vector<moecher::cpu_moe::block_q8_1> x_q8((size_t)M * (size_t)nb);
    for (int m = 0; m < M; ++m) moecher_cpu::quantize_bf16_to_q8_1_row((const uint16_t*)hidden_in + (size_t)m * K, x_q8.data() + (size_t)m * nb, K);
    const size_t rb = moecher_cpu::ggml_row_bytes_cpu(16, K);
    moecher_cpu::cpu_parallel_for_chunks(n_experts, 1, [&](int e0, int e1) {
        for (int eid = e0; eid < e1; ++eid) {
            int st = expert_offsets[eid], en = expert_offsets[eid + 1];
            if (en <= st || !expert_ptrs[eid]) continue;
            const uint8_t* ep = (const uint8_t*)expert_ptrs[eid];
            float s2 = expert_scales ? expert_scales[eid * 2 + 0] : 1.0f;
            for (int r = 0; r < N; ++r) {
                const uint8_t* wr = ep + (size_t)r * rb;
                for (int p = st; p < en; ++p) {
                    int m = expert_token_indices[p];
                    int k = expert_token_slots[p];
                    float v = moecher::cpu_moe::cpu_mmvq_row_dot(16, wr, x_q8.data() + (size_t)m * nb, K) * s2;
                    gate_out[((size_t)m * top_k + k) * N + r] = moecher_cpu::f32_to_bf16((v > 0.0f) ? (v * v) : 0.0f);
                }
            }
        }
    });
}

void moe_iq2_xxs_binned_down_scaled_residual_batch_cuda(
    __nv_bfloat16* hidden_out, const __nv_bfloat16* gate_in, const float* topk_weights,
    const int32_t* expert_offsets, const int32_t* expert_token_indices, const int32_t* expert_token_slots,
    const void* const* expert_ptrs, const float* expert_scales,
    int M, int N, int K, cudaStream_t s, int top_k, int n_experts, size_t down_offset_bytes)
{
    if (M <= 0 || N <= 0 || K <= 0 || top_k <= 0 || n_experts <= 0 || !hidden_out || !gate_in || !expert_offsets || !expert_token_indices || !expert_token_slots || !expert_ptrs) return;
    std::vector<int32_t> built_ids((size_t)(M * top_k), -1);
    for (int eid = 0; eid < n_experts; ++eid) {
        for (int p = expert_offsets[eid]; p < expert_offsets[eid + 1]; ++p) {
            int m = expert_token_indices[p];
            int k = expert_token_slots[p];
            if (m >= 0 && m < M && k >= 0 && k < top_k) built_ids[(size_t)m * top_k + k] = eid;
        }
    }
    moe_iq2_xxs_down_scaled_residual_m1_cuda(hidden_out, gate_in, built_ids.data(), topk_weights, expert_ptrs, expert_scales, N, K, s, top_k, n_experts, down_offset_bytes, M);
}

