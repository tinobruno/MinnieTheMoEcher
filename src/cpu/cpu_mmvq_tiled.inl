// ============================================================================
// cpu_mmvq_tiled.inl — Parameterized 256-bit Multi-Token Register-Tiled MMVQ
// Included twice inside `namespace moecher::cpu_moe`:
//   1. MMVQ_TILE_SUFFIX = _avx2,    MMVQ_TILE_IS_VNNI = 0 (AVX2 / SIMDe)
//   2. MMVQ_TILE_SUFFIX = _avxvnni, MMVQ_TILE_IS_VNNI = 1 (256-bit AVX-VNNI {vex} vpdpbusd)
//
// Uses interleaved 96-byte `CpuPackedQ8Blk` (1 pointer per token -> 4 GP regs total
// for N_TOKS=4, zero stack spills) and named YMM register accumulators (`acc0..acc3`
// via `if constexpr`, zero stack array / zero stack canary).
// ============================================================================

#define MMVQ_CAT2(a, b) a##b
#define MMVQ_CAT(a, b)  MMVQ_CAT2(a, b)
#define MMVQ_FN(name)   MMVQ_CAT(name, MMVQ_TILE_SUFFIX)

MMVQ_TILE_TARGET static inline void MMVQ_FN(pack_q8_vec)(
    const block_q8_1* __restrict__ x,
    int n_cols,
    CpuPackedQ8Blk* __restrict__ dst)
{
    const int nb = n_cols / 32;
#if MMVQ_TILE_IS_VNNI
    const __m256i zero = _mm256_setzero_si256();
    const __m256i c80  = _mm256_set1_epi8((char)0x80);
    for (int b = 0; b < nb; ++b) {
        const __m256i q = _mm256_loadu_si256((const __m256i*)x[b].qs);
        dst[b].q32     = q;
        dst[b].bias128 = _mm256_dpbusd_avx_epi32(zero, c80, q);
        dst[b].d       = cpu_fp16_to_fp32(x[b].data.data.d);
    }
#else
    const __m256i ones8 = _mm256_set1_epi8(1);
    for (int b = 0; b < nb; ++b) {
        const __m256i q  = _mm256_loadu_si256((const __m256i*)x[b].qs);
        const __m256i b1 = avx2_dot32_vec_u8_s8(ones8, q);
        dst[b].q32     = q;
        dst[b].bias128 = _mm256_slli_epi32(b1, 7);
        dst[b].d       = cpu_fp16_to_fp32(x[b].data.data.d);
    }
#endif
}

MMVQ_TILE_TARGET static __forceinline __m256i MMVQ_FN(dpbusd_u7_s8)(__m256i w_u7, __m256i q_s8) {
#if MMVQ_TILE_IS_VNNI
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w_u7, q_s8);
#else
    return avx2_dot32_vec_u8_s8(w_u7, q_s8);
#endif
}

MMVQ_TILE_TARGET static __forceinline __m256 MMVQ_FN(scale_pair_ps)(float s_lo, float s_hi) {
    return _mm256_blend_ps(_mm256_set1_ps(s_lo), _mm256_set1_ps(s_hi), 0xF0);
}

#define MMVQ_INIT_ACCS() \
    const CpuPackedQ8Blk* __restrict__ p0 = px[0]; \
    const CpuPackedQ8Blk* __restrict__ p1 = (N_TOKS > 1) ? px[1] : p0; \
    const CpuPackedQ8Blk* __restrict__ p2 = (N_TOKS > 2) ? px[2] : p0; \
    const CpuPackedQ8Blk* __restrict__ p3 = (N_TOKS > 3) ? px[3] : p0; \
    (void)p1; (void)p2; (void)p3; \
    __m256 acc0 = _mm256_setzero_ps(); \
    __m256 acc1 = _mm256_setzero_ps(); \
    __m256 acc2 = _mm256_setzero_ps(); \
    __m256 acc3 = _mm256_setzero_ps(); \
    (void)acc1; (void)acc2; (void)acc3

#define MMVQ_STORE_ACCS() \
    out_dots[0] = hsum256_ps_moe(acc0); \
    if constexpr (N_TOKS > 1) out_dots[1] = hsum256_ps_moe(acc1); \
    if constexpr (N_TOKS > 2) out_dots[2] = hsum256_ps_moe(acc2); \
    if constexpr (N_TOKS > 3) out_dots[3] = hsum256_ps_moe(acc3)

#define MMVQ_APPLY_TOKS(...) \
    do { \
        { const CpuPackedQ8Blk* __restrict__ pt = p0; __m256& acct = acc0; __VA_ARGS__ } \
        if constexpr (N_TOKS > 1) { const CpuPackedQ8Blk* __restrict__ pt = p1; __m256& acct = acc1; __VA_ARGS__ } \
        if constexpr (N_TOKS > 2) { const CpuPackedQ8Blk* __restrict__ pt = p2; __m256& acct = acc2; __VA_ARGS__ } \
        if constexpr (N_TOKS > 3) { const CpuPackedQ8Blk* __restrict__ pt = p3; __m256& acct = acc3; __VA_ARGS__ } \
    } while (0)

// TY = 8: Q8_0 (32 weights per block)
template <int N_TOKS>
MOECHER_CPU_NOINLINE MMVQ_TILE_TARGET static void MMVQ_FN(row_dot_q8_0_tiled)(
    const uint8_t* __restrict__ row,
    const CpuPackedQ8View* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 32;
    const block_q8_0* bq8 = (const block_q8_0*)row;
#if MMVQ_TILE_IS_VNNI
    const __m256i zero = _mm256_setzero_si256();
    const __m256i c80  = _mm256_set1_epi8((char)0x80);
#elif !(defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD))
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    MMVQ_INIT_ACCS();
    for (int b = 0; b < nb; ++b) {
        const float dw = cpu_fp16_to_fp32(bq8[b].d);
        const __m256i w_s8 = _mm256_loadu_si256((const __m256i*)bq8[b].qs);
#if MMVQ_TILE_IS_VNNI
        const __m256i w_u8 = _mm256_xor_si256(w_s8, c80);
        MMVQ_APPLY_TOKS({
            const __m256i dot = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, w_u8, pt[b].q32), pt[b].bias128);
            acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(dw * pt[b].d), acct);
        });
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        MMVQ_APPLY_TOKS({
            const __m256i dot = avx2_dot32_vec_s8_s8(w_s8, pt[b].q32);
            acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(dw * pt[b].d), acct);
        });
#else
        const __m256i w_abs = _mm256_abs_epi8(w_s8);
        MMVQ_APPLY_TOKS({
            const __m256i dot = _mm256_madd_epi16(_mm256_maddubs_epi16(w_abs, _mm256_sign_epi8(pt[b].q32, w_s8)), ones16);
            acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(dw * pt[b].d), acct);
        });
#endif
    }
    MMVQ_STORE_ACCS();
}

// TY = 2: Q4_0 (32 weights per block, unsigned nibble [0..15] with bias 8 = bias128 >> 4)
template <int N_TOKS>
MOECHER_CPU_NOINLINE MMVQ_TILE_TARGET static void MMVQ_FN(row_dot_q4_0_tiled)(
    const uint8_t* __restrict__ row,
    const CpuPackedQ8View* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 32;
    const block_q4_0* bq4 = (const block_q4_0*)row;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    MMVQ_INIT_ACCS();
    for (int b = 0; b < nb; ++b) {
        const float dw = cpu_fp16_to_fp32(bq4[b].d);
        const __m128i qs16 = _mm_loadu_si128((const __m128i*)bq4[b].qs);
        const __m128i lo   = _mm_and_si128(qs16, mask0f);
        const __m128i hi   = _mm_and_si128(_mm_srli_epi16(qs16, 4), mask0f);
        const __m256i w_u8 = _mm256_set_m128i(hi, lo);
        MMVQ_APPLY_TOKS({
            const __m256i dot = _mm256_sub_epi32(MMVQ_FN(dpbusd_u7_s8)(w_u8, pt[b].q32), _mm256_srai_epi32(pt[b].bias128, 4));
            acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(dw * pt[b].d), acct);
        });
    }
    MMVQ_STORE_ACCS();
}

// TY = 20: IQ4_NL (32 weights per block)
template <int N_TOKS>
MOECHER_CPU_NOINLINE MMVQ_TILE_TARGET static void MMVQ_FN(row_dot_iq4_nl_tiled)(
    const uint8_t* __restrict__ row,
    const CpuPackedQ8View* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 32;
    const block_iq4_nl* bq4 = (const block_iq4_nl*)row;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
#if MMVQ_TILE_IS_VNNI
    const __m128i lut128 = _mm_add_epi8(_mm_loadu_si128((const __m128i*)kvalues_iq4nl), _mm_set1_epi8((char)0x80));
    const __m256i zero   = _mm256_setzero_si256();
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const __m128i lut128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
#else
    const __m128i lut128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    MMVQ_INIT_ACCS();
    for (int b = 0; b < nb; ++b) {
        const float dw = cpu_fp16_to_fp32(bq4[b].d);
        const __m128i qs16 = _mm_loadu_si128((const __m128i*)bq4[b].qs);
        const __m128i lo   = _mm_shuffle_epi8(lut128, _mm_and_si128(qs16, mask0f));
        const __m128i hi   = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(qs16, 4), mask0f));
#if MMVQ_TILE_IS_VNNI
        const __m256i w_u8 = _mm256_set_m128i(hi, lo);
        MMVQ_APPLY_TOKS({
            const __m256i dot = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, w_u8, pt[b].q32), pt[b].bias128);
            acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(dw * pt[b].d), acct);
        });
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        const __m256i w_s8 = _mm256_set_m128i(hi, lo);
        MMVQ_APPLY_TOKS({
            const __m256i dot = avx2_dot32_vec_s8_s8(w_s8, pt[b].q32);
            acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(dw * pt[b].d), acct);
        });
#else
        const __m256i w_s8  = _mm256_set_m128i(hi, lo);
        const __m256i w_abs = _mm256_abs_epi8(w_s8);
        MMVQ_APPLY_TOKS({
            const __m256i dot = _mm256_madd_epi16(_mm256_maddubs_epi16(w_abs, _mm256_sign_epi8(pt[b].q32, w_s8)), ones16);
            acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(dw * pt[b].d), acct);
        });
#endif
    }
    MMVQ_STORE_ACCS();
}

// TY = 23: IQ4_XS (256 weights per block)
template <int N_TOKS>
MOECHER_CPU_NOINLINE MMVQ_TILE_TARGET static void MMVQ_FN(row_dot_iq4_xs_tiled)(
    const uint8_t* __restrict__ row,
    const CpuPackedQ8View* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_iq4_xs* bq4 = (const block_iq4_xs*)row;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
#if MMVQ_TILE_IS_VNNI
    const __m128i lut128 = _mm_add_epi8(_mm_loadu_si128((const __m128i*)kvalues_iq4nl), _mm_set1_epi8((char)0x80));
    const __m256i zero   = _mm256_setzero_si256();
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const __m128i lut128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
#else
    const __m128i lut128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    MMVQ_INIT_ACCS();
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d4 = cpu_fp16_to_fp32(bq4[kbx].d);
        for (int b = 0; b < 8; ++b) {
            const int blk_idx = kbx * 8 + b;
            const int iqs = 4 * b;
            const int ls  = ((bq4[kbx].scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4[kbx].scales_h >> (iqs / 2)) & 0x03) << 4);
            const float sc = d4 * (float)(ls - 32);
            const __m128i qs16 = _mm_loadu_si128((const __m128i*)(bq4[kbx].qs + 16 * b));
            const __m128i lo   = _mm_shuffle_epi8(lut128, _mm_and_si128(qs16, mask0f));
            const __m128i hi   = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(qs16, 4), mask0f));
#if MMVQ_TILE_IS_VNNI
            const __m256i w_u8 = _mm256_set_m128i(hi, lo);
            MMVQ_APPLY_TOKS({
                const __m256i dot = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, w_u8, pt[blk_idx].q32), pt[blk_idx].bias128);
                acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(sc * pt[blk_idx].d), acct);
            });
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            const __m256i w_s8 = _mm256_set_m128i(hi, lo);
            MMVQ_APPLY_TOKS({
                const __m256i dot = avx2_dot32_vec_s8_s8(w_s8, pt[blk_idx].q32);
                acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(sc * pt[blk_idx].d), acct);
            });
#else
            const __m256i w_s8  = _mm256_set_m128i(hi, lo);
            const __m256i w_abs = _mm256_abs_epi8(w_s8);
            MMVQ_APPLY_TOKS({
                const __m256i dot = _mm256_madd_epi16(_mm256_maddubs_epi16(w_abs, _mm256_sign_epi8(pt[blk_idx].q32, w_s8)), ones16);
                acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(sc * pt[blk_idx].d), acct);
            });
#endif
        }
    }
    MMVQ_STORE_ACCS();
}

// TY = 42: Q2_0 (64 weights per block, unsigned [0..3] with bias 1 = bias128 >> 7)
template <int N_TOKS>
MOECHER_CPU_NOINLINE MMVQ_TILE_TARGET static void MMVQ_FN(row_dot_q2_0_tiled)(
    const uint8_t* __restrict__ row,
    const CpuPackedQ8View* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 64;
    const block_q2_0* bq2 = (const block_q2_0*)row;
    const __m256i m03 = _mm256_set1_epi32(0x00030003);
    const __m256i m30 = _mm256_set1_epi32(0x03000300);
    MMVQ_INIT_ACCS();
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d2 = cpu_fp16_to_fp32(bq2[kbx].d);
        for (int iqs = 0; iqs < 2; ++iqs) {
            const int blk_idx = kbx * 2 + iqs;
            const __m256i v  = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(bq2[kbx].qs + iqs * 8)));
            const __m256i v0 = _mm256_or_si256(v, _mm256_slli_epi32(v, 12));
            const __m256i v1 = _mm256_or_si256(_mm256_slli_epi32(v, 6), _mm256_slli_epi32(v, 18));
            const __m256i u8 = _mm256_or_si256(_mm256_and_si256(v0, m03), _mm256_and_si256(v1, m30));
            MMVQ_APPLY_TOKS({
                const __m256i dot = _mm256_sub_epi32(MMVQ_FN(dpbusd_u7_s8)(u8, pt[blk_idx].q32), _mm256_srai_epi32(pt[blk_idx].bias128, 7));
                acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(d2 * pt[blk_idx].d), acct);
            });
        }
    }
    MMVQ_STORE_ACCS();
}

// TY = 16: IQ2_XXS (256 weights per block)
template <int N_TOKS>
MOECHER_CPU_NOINLINE MMVQ_TILE_TARGET static void MMVQ_FN(row_dot_iq2_xxs_tiled)(
    const uint8_t* __restrict__ row,
    const CpuPackedQ8View* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*)row;
    const __m256i ones8 = _mm256_set1_epi8(1);
    MMVQ_INIT_ACCS();
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d2 = 0.125f * cpu_fp16_to_fp32(bq2[kbx].d);
        for (int b = 0; b < 8; ++b) {
            const int blk_idx = kbx * 8 + b;
            const uint8_t* aux8 = (const uint8_t*)(bq2[kbx].qs + 4 * b);
            uint32_t aux32;
            std::memcpy(&aux32, bq2[kbx].qs + 4 * b + 2, sizeof(uint32_t));
            const __m256i grid_u8 = _mm256_set_epi64x(
                (long long)iq2xxs_grid[aux8[3]], (long long)iq2xxs_grid[aux8[2]],
                (long long)iq2xxs_grid[aux8[1]], (long long)iq2xxs_grid[aux8[0]]);
            const __m256i signs = _mm256_or_si256(
                _mm256_set_epi64x(
                    (long long)ksigns64[(aux32 >> 21) & 0x7F], (long long)ksigns64[(aux32 >> 14) & 0x7F],
                    (long long)ksigns64[(aux32 >>  7) & 0x7F], (long long)ksigns64[(aux32 >>  0) & 0x7F]),
                ones8);
            const float sc = d2 * (float)((aux32 >> 27) | 1u);
            MMVQ_APPLY_TOKS({
                const __m256i dot = MMVQ_FN(dpbusd_u7_s8)(grid_u8, _mm256_sign_epi8(pt[blk_idx].q32, signs));
                acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(sc * pt[blk_idx].d), acct);
            });
        }
    }
    MMVQ_STORE_ACCS();
}

// TY = 17: IQ2_XS (256 weights per block — Qwen4-35B-A3B 16g_fast Gate/Up!)
template <int N_TOKS>
MOECHER_CPU_NOINLINE MMVQ_TILE_TARGET static void MMVQ_FN(row_dot_iq2_xs_tiled)(
    const uint8_t* __restrict__ row,
    const CpuPackedQ8View* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_iq2_xs* bq2 = (const block_iq2_xs*)row;
    const __m256i ones8 = _mm256_set1_epi8(1);
    MMVQ_INIT_ACCS();
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d2 = 0.125f * cpu_fp16_to_fp32(bq2[kbx].d);
        for (int b = 0; b < 8; ++b) {
            const int blk_idx = kbx * 8 + b;
            const uint16_t* q2 = bq2[kbx].qs + 4 * b;
            const __m256i grid_u8 = _mm256_set_epi64x(
                (long long)iq2xs_grid[q2[3] & 0x1FF], (long long)iq2xs_grid[q2[2] & 0x1FF],
                (long long)iq2xs_grid[q2[1] & 0x1FF], (long long)iq2xs_grid[q2[0] & 0x1FF]);
            const __m256i signs = _mm256_or_si256(
                _mm256_set_epi64x(
                    (long long)ksigns64[q2[3] >> 9], (long long)ksigns64[q2[2] >> 9],
                    (long long)ksigns64[q2[1] >> 9], (long long)ksigns64[q2[0] >> 9]),
                ones8);
            const float sc0 = d2 * (float)(2 * (bq2[kbx].scales[b] & 0x0F) + 1);
            const float sc1 = d2 * (float)(2 * (bq2[kbx].scales[b] >> 4)   + 1);
            MMVQ_APPLY_TOKS({
                const float d8 = pt[blk_idx].d;
                const __m256i dot = MMVQ_FN(dpbusd_u7_s8)(grid_u8, _mm256_sign_epi8(pt[blk_idx].q32, signs));
                acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), MMVQ_FN(scale_pair_ps)(sc0 * d8, sc1 * d8), acct);
            });
        }
    }
    MMVQ_STORE_ACCS();
}

// TY = 22: IQ2_S (256 weights per block)
template <int N_TOKS>
MOECHER_CPU_NOINLINE MMVQ_TILE_TARGET static void MMVQ_FN(row_dot_iq2_s_tiled)(
    const uint8_t* __restrict__ row,
    const CpuPackedQ8View* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_iq2_s* bq2 = (const block_iq2_s*)row;
    MMVQ_INIT_ACCS();
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d2 = 0.125f * cpu_fp16_to_fp32(bq2[kbx].d);
        for (int b = 0; b < 8; ++b) {
            const int blk_idx = kbx * 8 + b;
            const uint8_t* qs = bq2[kbx].qs + 4 * b;
            const int qh = bq2[kbx].qh[b];
            uint32_t signs32;
            std::memcpy(&signs32, bq2[kbx].qs + 32 + 4 * b, sizeof(uint32_t));
            const __m256i grid_u8 = _mm256_set_epi64x(
                (long long)iq2s_grid[qs[3] | ((qh << 2) & 0x300)],
                (long long)iq2s_grid[qs[2] | ((qh << 4) & 0x300)],
                (long long)iq2s_grid[qs[1] | ((qh << 6) & 0x300)],
                (long long)iq2s_grid[qs[0] | ((qh << 8) & 0x300)]);
            const __m256i signs = unpack_signs32_to_pm1(signs32);
            const float sc0 = d2 * (float)(2 * (bq2[kbx].scales[b] & 0x0F) + 1);
            const float sc1 = d2 * (float)(2 * (bq2[kbx].scales[b] >> 4)   + 1);
            MMVQ_APPLY_TOKS({
                const float d8 = pt[blk_idx].d;
                const __m256i dot = MMVQ_FN(dpbusd_u7_s8)(grid_u8, _mm256_sign_epi8(pt[blk_idx].q32, signs));
                acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), MMVQ_FN(scale_pair_ps)(sc0 * d8, sc1 * d8), acct);
            });
        }
    }
    MMVQ_STORE_ACCS();
}

// TY = 18: IQ3_XXS (256 weights per block — Qwen4-35B-A3B 16g_fast Gate/Up/Down!)
template <int N_TOKS>
MOECHER_CPU_NOINLINE MMVQ_TILE_TARGET static void MMVQ_FN(row_dot_iq3_xxs_tiled)(
    const uint8_t* __restrict__ row,
    const CpuPackedQ8View* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*)row;
    const __m256i ones8 = _mm256_set1_epi8(1);
    MMVQ_INIT_ACCS();
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d3 = 0.25f * cpu_fp16_to_fp32(bq3[kbx].d);
        for (int b = 0; b < 8; ++b) {
            const int blk_idx = kbx * 8 + b;
            const uint8_t* q3 = bq3[kbx].qs + 8 * b;
            uint32_t aux32;
            std::memcpy(&aux32, bq3[kbx].qs + 64 + 4 * b, sizeof(uint32_t));
            const __m256i grid_u8 = _mm256_set_epi32(
                (int)iq3xxs_grid[q3[7]], (int)iq3xxs_grid[q3[6]], (int)iq3xxs_grid[q3[5]], (int)iq3xxs_grid[q3[4]],
                (int)iq3xxs_grid[q3[3]], (int)iq3xxs_grid[q3[2]], (int)iq3xxs_grid[q3[1]], (int)iq3xxs_grid[q3[0]]);
            const __m256i signs = _mm256_or_si256(
                _mm256_set_epi64x(
                    (long long)ksigns64[(aux32 >> 21) & 0x7F], (long long)ksigns64[(aux32 >> 14) & 0x7F],
                    (long long)ksigns64[(aux32 >>  7) & 0x7F], (long long)ksigns64[(aux32 >>  0) & 0x7F]),
                ones8);
            const float sc = d3 * (float)(2 * (int)(aux32 >> 28) + 1);
            MMVQ_APPLY_TOKS({
                const __m256i dot = MMVQ_FN(dpbusd_u7_s8)(grid_u8, _mm256_sign_epi8(pt[blk_idx].q32, signs));
                acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(sc * pt[blk_idx].d), acct);
            });
        }
    }
    MMVQ_STORE_ACCS();
}

// TY = 21: IQ3_S (256 weights per block)
template <int N_TOKS>
MOECHER_CPU_NOINLINE MMVQ_TILE_TARGET static void MMVQ_FN(row_dot_iq3_s_tiled)(
    const uint8_t* __restrict__ row,
    const CpuPackedQ8View* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_iq3_s* bq3 = (const block_iq3_s*)row;
    MMVQ_INIT_ACCS();
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d3 = cpu_fp16_to_fp32(bq3[kbx].d);
        for (int b = 0; b < 8; ++b) {
            const int blk_idx = kbx * 8 + b;
            const uint8_t* qs = bq3[kbx].qs + 8 * b;
            const int qh = bq3[kbx].qh[b];
            uint32_t signs32;
            std::memcpy(&signs32, bq3[kbx].signs + 4 * b, sizeof(uint32_t));
            const __m256i grid_u8 = _mm256_set_epi32(
                (int)iq3s_grid[qs[7] | ((qh << 1) & 0x100)], (int)iq3s_grid[qs[6] | ((qh << 2) & 0x100)],
                (int)iq3s_grid[qs[5] | ((qh << 3) & 0x100)], (int)iq3s_grid[qs[4] | ((qh << 4) & 0x100)],
                (int)iq3s_grid[qs[3] | ((qh << 5) & 0x100)], (int)iq3s_grid[qs[2] | ((qh << 6) & 0x100)],
                (int)iq3s_grid[qs[1] | ((qh << 7) & 0x100)], (int)iq3s_grid[qs[0] | ((qh << 8) & 0x100)]);
            const __m256i signs = unpack_signs32_to_pm1(signs32);
            const float sc = d3 * (float)(1 + 2 * ((bq3[kbx].scales[b / 2] >> ((b & 1) * 4)) & 0x0F));
            MMVQ_APPLY_TOKS({
                const __m256i dot = MMVQ_FN(dpbusd_u7_s8)(grid_u8, _mm256_sign_epi8(pt[blk_idx].q32, signs));
                acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(sc * pt[blk_idx].d), acct);
            });
        }
    }
    MMVQ_STORE_ACCS();
}

// TY = 29: IQ1_M (256 weights per block, w_s8 in {-9,-7,-1,+1,+7,+9})
template <int N_TOKS>
MOECHER_CPU_NOINLINE MMVQ_TILE_TARGET static void MMVQ_FN(row_dot_iq1_m_tiled)(
    const uint8_t* __restrict__ row,
    const CpuPackedQ8View* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_iq1_m* bq1 = (const block_iq1_m*)row;
    const __m256i eight8 = _mm256_set1_epi8(8);
    MMVQ_INIT_ACCS();
    for (int kbx = 0; kbx < nb; ++kbx) {
        const uint16_t* sc = (const uint16_t*)bq1[kbx].scales;
        const uint16_t u16_scale = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
        const float d_super = 0.125f * cpu_fp16_to_fp32(u16_scale);
        for (int iqs = 0; iqs < 8; ++iqs) {
            const int blk_idx = kbx * 8 + iqs;
            const uint8_t* qs = bq1[kbx].qs + 4 * iqs;
            const uint8_t qh0 = bq1[kbx].qh[2 * iqs + 0];
            const uint8_t qh1 = bq1[kbx].qh[2 * iqs + 1];
            const int qhl0 = (qh0 >> 0) & 0x0F;
            const int qhl1 = (qh0 >> 4) & 0x0F;
            const int qhl2 = (qh1 >> 0) & 0x0F;
            const int qhl3 = (qh1 >> 4) & 0x0F;
            const __m256i g_s8 = _mm256_set_epi64x(
                (long long)iq1s_grid[qs[3] | ((qhl3 & 0x07) << 8)],
                (long long)iq1s_grid[qs[2] | ((qhl2 & 0x07) << 8)],
                (long long)iq1s_grid[qs[1] | ((qhl1 & 0x07) << 8)],
                (long long)iq1s_grid[qs[0] | ((qhl0 & 0x07) << 8)]);
            const __m256i delta_pm1 = _mm256_set_epi64x(
                (qhl3 & 0x08) ? -0x0101010101010101LL : 0x0101010101010101LL,
                (qhl2 & 0x08) ? -0x0101010101010101LL : 0x0101010101010101LL,
                (qhl1 & 0x08) ? -0x0101010101010101LL : 0x0101010101010101LL,
                (qhl0 & 0x08) ? -0x0101010101010101LL : 0x0101010101010101LL);
            const __m256i w8    = _mm256_add_epi8(_mm256_sign_epi8(eight8, g_s8), delta_pm1);
            const __m256i w_abs = _mm256_abs_epi8(w8);
            const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
            const float sc0 = d_super * (float)(2 * ((tmp >> 0) & 0x07) + 1);
            const float sc1 = d_super * (float)(2 * ((tmp >> 3) & 0x07) + 1);
            MMVQ_APPLY_TOKS({
                const float d8 = pt[blk_idx].d;
                const __m256i dot = MMVQ_FN(dpbusd_u7_s8)(w_abs, _mm256_sign_epi8(pt[blk_idx].q32, w8));
                acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), MMVQ_FN(scale_pair_ps)(sc0 * d8, sc1 * d8), acct);
            });
        }
    }
    MMVQ_STORE_ACCS();
}

// TY = 10: Q2_K (256 weights per block)
template <int N_TOKS>
MOECHER_CPU_NOINLINE MMVQ_TILE_TARGET static void MMVQ_FN(row_dot_q2_K_tiled)(
    const uint8_t* __restrict__ row,
    const CpuPackedQ8View* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_q2_K* bq2 = (const block_q2_K*)row;
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    MMVQ_INIT_ACCS();
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d2 = cpu_fp16_to_fp32(bq2[kbx].data.data.d);
        const float m2 = cpu_fp16_to_fp32(bq2[kbx].data.data.dmin);
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            __m256i q_cur = _mm256_loadu_si256((const __m256i*)(bq2[kbx].qs + 32 * half_idx));
            const uint8_t* sc = bq2[kbx].scales + 8 * half_idx;
            for (int l = 0; l < 4; ++l) {
                const int blk_idx = kbx * 8 + half_idx * 4 + l;
                const uint8_t sc0 = sc[2 * l + 0];
                const uint8_t sc1 = sc[2 * l + 1];
                const float sd0 = d2 * (float)(sc0 & 0x0F), sd1 = d2 * (float)(sc1 & 0x0F);
                const float sm0 = -m2 * (float)(sc0 >> 4),  sm1 = -m2 * (float)(sc1 >> 4);
                const __m256i qv = _mm256_and_si256(q_cur, mask03);
                q_cur = _mm256_srli_epi16(q_cur, 2);
                MMVQ_APPLY_TOKS({
                    const float d8 = pt[blk_idx].d;
                    const __m256i dot = MMVQ_FN(dpbusd_u7_s8)(qv, pt[blk_idx].q32);
                    const __m256i b1  = _mm256_srai_epi32(pt[blk_idx].bias128, 7);
                    acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), MMVQ_FN(scale_pair_ps)(sd0 * d8, sd1 * d8), acct);
                    acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(b1),  MMVQ_FN(scale_pair_ps)(sm0 * d8, sm1 * d8), acct);
                });
            }
        }
    }
    MMVQ_STORE_ACCS();
}

// TY = 11: Q3_K (256 weights per block, unsigned [0..7] with bias 4 = bias128 >> 5)
template <int N_TOKS>
MOECHER_CPU_NOINLINE MMVQ_TILE_TARGET static void MMVQ_FN(row_dot_q3_K_tiled)(
    const uint8_t* __restrict__ row,
    const CpuPackedQ8View* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_q3_K* bq3 = (const block_q3_K*)row;
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    const __m256i mask01 = _mm256_set1_epi8(0x01);
    MMVQ_INIT_ACCS();
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d3 = cpu_fp16_to_fp32(bq3[kbx].d);
        uint32_t aux[4];
        std::memcpy(aux, bq3[kbx].scales, 12);
        const uint32_t tmp = aux[2];
        const uint32_t kmask1 = 0x03030303u;
        const uint32_t kmask2 = 0x0f0f0f0fu;
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* scales = (const int8_t*)aux;
        __m256i hm_cur = _mm256_loadu_si256((const __m256i*)bq3[kbx].hmask);
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            __m256i q_cur = _mm256_loadu_si256((const __m256i*)(bq3[kbx].qs + 32 * half_idx));
            for (int l = 0; l < 4; ++l) {
                const int blk_idx = kbx * 8 + half_idx * 4 + l;
                const int is0 = 8 * half_idx + 2 * l + 0;
                const int is1 = 8 * half_idx + 2 * l + 1;
                const float sc0 = d3 * (float)((int)scales[is0] - 32);
                const float sc1 = d3 * (float)((int)scales[is1] - 32);
                const __m256i lo2  = _mm256_and_si256(q_cur, mask03);
                const __m256i hi4  = _mm256_slli_epi16(_mm256_and_si256(hm_cur, mask01), 2);
                const __m256i w_u8 = _mm256_or_si256(lo2, hi4);
                q_cur  = _mm256_srli_epi16(q_cur, 2);
                hm_cur = _mm256_srli_epi16(hm_cur, 1);
                MMVQ_APPLY_TOKS({
                    const float d8 = pt[blk_idx].d;
                    const __m256i dot = _mm256_sub_epi32(MMVQ_FN(dpbusd_u7_s8)(w_u8, pt[blk_idx].q32), _mm256_srai_epi32(pt[blk_idx].bias128, 5));
                    acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), MMVQ_FN(scale_pair_ps)(sc0 * d8, sc1 * d8), acct);
                });
            }
        }
    }
    MMVQ_STORE_ACCS();
}

// TY = 12: Q4_K (256 weights per block)
template <int N_TOKS>
MOECHER_CPU_NOINLINE MMVQ_TILE_TARGET static void MMVQ_FN(row_dot_q4_K_tiled)(
    const uint8_t* __restrict__ row,
    const CpuPackedQ8View* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_q4_K* bq4 = (const block_q4_K*)row;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    MMVQ_INIT_ACCS();
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d4 = cpu_fp16_to_fp32(bq4[kbx].data.data.d);
        const float m4 = cpu_fp16_to_fp32(bq4[kbx].data.data.dmin);
        for (int j = 0; j < 4; ++j) {
            const int bo0 = kbx * 8 + 2 * j + 0;
            const int bo1 = kbx * 8 + 2 * j + 1;
            uint16_t aux[2];
            cpu_k_scale_min(bq4[kbx].scales, 2 * j, aux);
            const uint8_t* sc = (const uint8_t*)aux;
            const uint8_t* mn = sc + 2;
            const __m256i qs32  = _mm256_loadu_si256((const __m256i*)(bq4[kbx].qs + 32 * j));
            const __m256i w0_u8 = _mm256_and_si256(qs32, mask0f);
            const __m256i w1_u8 = _mm256_and_si256(_mm256_srli_epi16(qs32, 4), mask0f);
            const float sd0 = d4 * (float)sc[0], sd1 = d4 * (float)sc[1];
            const float sm0 = -m4 * (float)mn[0], sm1 = -m4 * (float)mn[1];
            MMVQ_APPLY_TOKS({
                const float d8_0 = pt[bo0].d, d8_1 = pt[bo1].d;
                const __m256i dot0 = MMVQ_FN(dpbusd_u7_s8)(w0_u8, pt[bo0].q32);
                const __m256i dot1 = MMVQ_FN(dpbusd_u7_s8)(w1_u8, pt[bo1].q32);
                const __m256i b1_0 = _mm256_srai_epi32(pt[bo0].bias128, 7);
                const __m256i b1_1 = _mm256_srai_epi32(pt[bo1].bias128, 7);
                acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot0), _mm256_set1_ps(sd0 * d8_0), acct);
                acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(b1_0), _mm256_set1_ps(sm0 * d8_0), acct);
                acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot1), _mm256_set1_ps(sd1 * d8_1), acct);
                acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(b1_1), _mm256_set1_ps(sm1 * d8_1), acct);
            });
        }
    }
    MMVQ_STORE_ACCS();
}

// TY = 13: Q5_K (256 weights per block)
template <int N_TOKS>
MOECHER_CPU_NOINLINE MMVQ_TILE_TARGET static void MMVQ_FN(row_dot_q5_K_tiled)(
    const uint8_t* __restrict__ row,
    const CpuPackedQ8View* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_q5_K* bq5 = (const block_q5_K*)row;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i mask01 = _mm256_set1_epi8(0x01);
    const __m256i mask02 = _mm256_set1_epi8(0x02);
    MMVQ_INIT_ACCS();
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d5 = cpu_fp16_to_fp32(bq5[kbx].data.data.d);
        const float m5 = cpu_fp16_to_fp32(bq5[kbx].data.data.dmin);
        __m256i qh_cur = _mm256_loadu_si256((const __m256i*)bq5[kbx].qh);
        for (int j = 0; j < 4; ++j) {
            const int bo0 = kbx * 8 + 2 * j + 0;
            const int bo1 = kbx * 8 + 2 * j + 1;
            uint16_t aux[2];
            cpu_k_scale_min(bq5[kbx].scales, 2 * j, aux);
            const uint8_t* sc = (const uint8_t*)aux;
            const uint8_t* mn = sc + 2;
            const __m256i qs32  = _mm256_loadu_si256((const __m256i*)(bq5[kbx].qs + 32 * j));
            const __m256i h0    = _mm256_slli_epi16(_mm256_and_si256(qh_cur, mask01), 4);
            const __m256i h1    = _mm256_slli_epi16(_mm256_and_si256(qh_cur, mask02), 3);
            qh_cur = _mm256_srli_epi16(qh_cur, 2);
            const __m256i w0_u8 = _mm256_or_si256(_mm256_and_si256(qs32, mask0f), h0);
            const __m256i w1_u8 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qs32, 4), mask0f), h1);
            const float sd0 = d5 * (float)sc[0], sd1 = d5 * (float)sc[1];
            const float sm0 = -m5 * (float)mn[0], sm1 = -m5 * (float)mn[1];
            MMVQ_APPLY_TOKS({
                const float d8_0 = pt[bo0].d, d8_1 = pt[bo1].d;
                const __m256i dot0 = MMVQ_FN(dpbusd_u7_s8)(w0_u8, pt[bo0].q32);
                const __m256i dot1 = MMVQ_FN(dpbusd_u7_s8)(w1_u8, pt[bo1].q32);
                const __m256i b1_0 = _mm256_srai_epi32(pt[bo0].bias128, 7);
                const __m256i b1_1 = _mm256_srai_epi32(pt[bo1].bias128, 7);
                acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot0), _mm256_set1_ps(sd0 * d8_0), acct);
                acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(b1_0), _mm256_set1_ps(sm0 * d8_0), acct);
                acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot1), _mm256_set1_ps(sd1 * d8_1), acct);
                acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(b1_1), _mm256_set1_ps(sm1 * d8_1), acct);
            });
        }
    }
    MMVQ_STORE_ACCS();
}

// TY = 14: Q6_K (256 weights per block, unsigned [0..63] with bias 32 = bias128 >> 2)
template <int N_TOKS>
MOECHER_CPU_NOINLINE MMVQ_TILE_TARGET static void MMVQ_FN(row_dot_q6_K_tiled)(
    const uint8_t* __restrict__ row,
    const CpuPackedQ8View* __restrict__ px,
    int n_cols,
    float* __restrict__ out_dots)
{
    const int nb = n_cols / 256;
    const block_q6_K* bq6 = (const block_q6_K*)row;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    MMVQ_INIT_ACCS();
    for (int kbx = 0; kbx < nb; ++kbx) {
        const float d6 = cpu_fp16_to_fp32(bq6[kbx].d);
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const uint8_t* ql = bq6[kbx].ql + 64 * half_idx;
            const uint8_t* qh = bq6[kbx].qh + 32 * half_idx;
            const int8_t*  sc = bq6[kbx].scales + 8 * half_idx;
            const __m256i ql0 = _mm256_loadu_si256((const __m256i*)(ql + 0));
            const __m256i ql1 = _mm256_loadu_si256((const __m256i*)(ql + 32));
            const __m256i qh0 = _mm256_loadu_si256((const __m256i*)qh);
            const __m256i wu[4] = {
                _mm256_or_si256(_mm256_and_si256(ql0, mask0f), _mm256_slli_epi16(_mm256_and_si256(qh0, mask03), 4)),
                _mm256_or_si256(_mm256_and_si256(ql1, mask0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 2), mask03), 4)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 4), mask03), 4)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 6), mask03), 4))
            };
            for (int b = 0; b < 4; ++b) {
                const int blk_idx = kbx * 8 + 4 * half_idx + b;
                const float sc0 = d6 * (float)sc[2 * b + 0];
                const float sc1 = d6 * (float)sc[2 * b + 1];
                MMVQ_APPLY_TOKS({
                    const float d8 = pt[blk_idx].d;
                    const __m256i dot = _mm256_sub_epi32(MMVQ_FN(dpbusd_u7_s8)(wu[b], pt[blk_idx].q32), _mm256_srai_epi32(pt[blk_idx].bias128, 2));
                    acct = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), MMVQ_FN(scale_pair_ps)(sc0 * d8, sc1 * d8), acct);
                });
            }
        }
    }
    MMVQ_STORE_ACCS();
}

template <int N_TOKS>
MMVQ_TILE_TARGET static inline void MMVQ_FN(cpu_mmvq_row_dot_tile)(
    int32_t ggml_type,
    const uint8_t* __restrict__ row,
    const CpuPackedQ8View* __restrict__ px,
    const block_q8_1* const* __restrict__ raw_x,
    int n_cols,
    float* __restrict__ out_dots)
{
    switch (ggml_type) {
        case 8:  MMVQ_FN(row_dot_q8_0_tiled)<N_TOKS>(row, px, n_cols, out_dots);    return;
        case 2:  MMVQ_FN(row_dot_q4_0_tiled)<N_TOKS>(row, px, n_cols, out_dots);    return;
        case 20: MMVQ_FN(row_dot_iq4_nl_tiled)<N_TOKS>(row, px, n_cols, out_dots);  return;
        case 23: MMVQ_FN(row_dot_iq4_xs_tiled)<N_TOKS>(row, px, n_cols, out_dots);  return;
        case 42: MMVQ_FN(row_dot_q2_0_tiled)<N_TOKS>(row, px, n_cols, out_dots);    return;
        case 16: MMVQ_FN(row_dot_iq2_xxs_tiled)<N_TOKS>(row, px, n_cols, out_dots); return;
        case 17: MMVQ_FN(row_dot_iq2_xs_tiled)<N_TOKS>(row, px, n_cols, out_dots);  return;
        case 22: MMVQ_FN(row_dot_iq2_s_tiled)<N_TOKS>(row, px, n_cols, out_dots);   return;
        case 18: MMVQ_FN(row_dot_iq3_xxs_tiled)<N_TOKS>(row, px, n_cols, out_dots); return;
        case 21: MMVQ_FN(row_dot_iq3_s_tiled)<N_TOKS>(row, px, n_cols, out_dots);   return;
        case 29: MMVQ_FN(row_dot_iq1_m_tiled)<N_TOKS>(row, px, n_cols, out_dots);   return;
        case 10: MMVQ_FN(row_dot_q2_K_tiled)<N_TOKS>(row, px, n_cols, out_dots);    return;
        case 11: MMVQ_FN(row_dot_q3_K_tiled)<N_TOKS>(row, px, n_cols, out_dots);    return;
        case 12: MMVQ_FN(row_dot_q4_K_tiled)<N_TOKS>(row, px, n_cols, out_dots);    return;
        case 13: MMVQ_FN(row_dot_q5_K_tiled)<N_TOKS>(row, px, n_cols, out_dots);    return;
        case 14: MMVQ_FN(row_dot_q6_K_tiled)<N_TOKS>(row, px, n_cols, out_dots);    return;
        default:
            for (int t = 0; t < N_TOKS; ++t) {
                out_dots[t] = cpu_mmvq_row_dot(ggml_type, row, raw_x[t], n_cols);
            }
            return;
    }
}

MMVQ_TILE_TARGET static inline void MMVQ_FN(cpu_mmvq_row_dot_multi)(
    int32_t ggml_type,
    const uint8_t* __restrict__ row,
    const CpuPackedQ8View* __restrict__ px,
    const block_q8_1* const* __restrict__ raw_x,
    int n_cols,
    int n_toks,
    float* __restrict__ out_dots)
{
    int t = 0;
    for (; t + 4 <= n_toks; t += 4) {
        MMVQ_FN(cpu_mmvq_row_dot_tile)<4>(ggml_type, row, px + t, raw_x + t, n_cols, out_dots + t);
    }
    if (t + 2 <= n_toks) {
        MMVQ_FN(cpu_mmvq_row_dot_tile)<2>(ggml_type, row, px + t, raw_x + t, n_cols, out_dots + t);
        t += 2;
    }
    if (t < n_toks) {
        MMVQ_FN(cpu_mmvq_row_dot_tile)<1>(ggml_type, row, px + t, raw_x + t, n_cols, out_dots + t);
    }
}

#undef MMVQ_APPLY_TOKS
#undef MMVQ_STORE_ACCS
#undef MMVQ_INIT_ACCS
#undef MMVQ_FN
#undef MMVQ_CAT
#undef MMVQ_CAT2
