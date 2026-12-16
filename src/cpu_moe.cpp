#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "cpu_moe.hpp"

#include <immintrin.h>
#ifdef _WIN32
#include <intrin.h>
#include <windows.h>
#define Q4_FORCEINLINE __forceinline
#define Q4_NOINLINE    __declspec(noinline)
static inline void* q4_aligned_alloc(size_t n, size_t a) { return _aligned_malloc(n, a); }
static inline void  q4_aligned_free(void* p) { _aligned_free(p); }
static inline void  q4_rw_barrier() { _ReadWriteBarrier(); }
#else
#include <cpuid.h>
#include <pthread.h>
#include <sched.h>
#include <stdlib.h>
#define Q4_FORCEINLINE __attribute__((always_inline)) inline
#define Q4_NOINLINE    __attribute__((noinline))
static inline void* q4_aligned_alloc(size_t n, size_t a) {
    void* p = nullptr;
    return (posix_memalign(&p, a, n) == 0) ? p : nullptr;
}
static inline void  q4_aligned_free(void* p) { free(p); }
static inline void  q4_rw_barrier() { asm volatile("" ::: "memory"); }
#endif

#if defined(_MSC_VER) || (defined(__AVXVNNI__) && (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 12)))
#define Q4_HAS_AVXVNNI 1
static Q4_FORCEINLINE __m256i q4_dpbusd_avx(__m256i acc, __m256i a, __m256i b) {
    return _mm256_dpbusd_avx_epi32(acc, a, b);
}
#else
#define Q4_HAS_AVXVNNI 0
static Q4_FORCEINLINE __m256i q4_dpbusd_avx(__m256i acc, __m256i a, __m256i b) {
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1)));
}
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace q4sm75 {

// Exact IQ4_NL LUT shifted by +127 -> unsigned uint8 in [0..240] for 1-insn VEX AVX-VNNI vpdpbusd!
alignas(32) static constexpr uint8_t kIQ4NL_U8[16] = {
    0, 23, 44, 62, 78, 92, 105, 117, 128, 140, 152, 165, 180, 196, 216, 240
};
alignas(32) static constexpr int8_t kIQ4NL_S8[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static Q4_FORCEINLINE int32_t sum127_block32(const int8_t* x, bool use_vnni) {
    __m256i x8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x));
    __m256i d32;
    if (use_vnni) {
        d32 = q4_dpbusd_avx(_mm256_setzero_si256(), _mm256_set1_epi8(127), x8);
    } else {
        __m256i p16 = _mm256_maddubs_epi16(_mm256_set1_epi8(1), x8);
        d32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(127));
    }
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(d32), _mm256_extracti128_si256(d32, 1));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s4);
}

// Full 256-bit lane-parallel 4-row horizontal sum -> ONLY 1 cross-lane vextracti128 instead of 4!
static Q4_FORCEINLINE __m128i hsum4_256(__m256i a0, __m256i a1, __m256i a2, __m256i a3) {
    __m256i p01 = _mm256_add_epi32(_mm256_unpacklo_epi32(a0, a1), _mm256_unpackhi_epi32(a0, a1));
    __m256i p23 = _mm256_add_epi32(_mm256_unpacklo_epi32(a2, a3), _mm256_unpackhi_epi32(a2, a3));
    __m256i h   = _mm256_add_epi32(_mm256_unpacklo_epi64(p01, p23), _mm256_unpackhi_epi64(p01, p23));
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
}

// Dedicated ultra-lean m=1 IQ4_XS GU kernel (zero spills, 1x cross-lane op, tiny I-cache footprint!)
template <bool USE_VNNI>
static Q4_NOINLINE void eval_gu_tile4_m1(const CpuGuTile4& __restrict T,
                                                  const int8_t* __restrict xp,
                                                  const float* __restrict xdp,
                                                  const int32_t* __restrict sp,
                                                  float* __restrict out4) {
    __m128i l128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(USE_VNNI ? (const void*)kIQ4NL_U8 : (const void*)kIQ4NL_S8));
    __m256i lut = _mm256_set_m128i(l128, l128);
    __m256i m0f = _mm256_set1_epi8(0x0F);
    __m256i ones16 = _mm256_set1_epi16(1);
    __m256i z = _mm256_setzero_si256();
    __m128 acc = _mm_setzero_ps();

    for (int sb = 0; sb < 8; ++sb) {
        const __m128 d_sb = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(T.d[sb])));
        const int blk0 = sb * 8;
        if (sb + 1 < 8) {
            const char* np = reinterpret_cast<const char*>(T.qs[blk0 + 8]);
            _mm_prefetch(np + 0,   _MM_HINT_T0);
            _mm_prefetch(np + 128, _MM_HINT_T0);
            _mm_prefetch(np + 256, _MM_HINT_T0);
            _mm_prefetch(np + 384, _MM_HINT_T0);
        }
        for (int ib = 0; ib < 8; ++ib) {
            const int blk = blk0 + ib;
            const uint8_t* qp = T.qs[blk];
            __m128i r0 = _mm_load_si128(reinterpret_cast<const __m128i*>(qp));
            __m128i r1 = _mm_load_si128(reinterpret_cast<const __m128i*>(qp + 16));
            __m128i r2 = _mm_load_si128(reinterpret_cast<const __m128i*>(qp + 32));
            __m128i r3 = _mm_load_si128(reinterpret_cast<const __m128i*>(qp + 48));
            __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r0, 4), r0), m0f));
            __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r1, 4), r1), m0f));
            __m256i w2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r2, 4), r2), m0f));
            __m256i w3 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r3, 4), r3), m0f));

            __m128i ls32 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int32_t*>(T.ls[blk])));
            __m128 sc = _mm_mul_ps(d_sb, _mm_cvtepi32_ps(ls32));
            __m256i x8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + blk * 32));

            __m256i d0, d1, d2, d3;
            if constexpr (USE_VNNI) {
                d0 = q4_dpbusd_avx(z, w0, x8);
                d1 = q4_dpbusd_avx(z, w1, x8);
                d2 = q4_dpbusd_avx(z, w2, x8);
                d3 = q4_dpbusd_avx(z, w3, x8);
            } else {
                d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x8, w0)), ones16);
                d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x8, w1)), ones16);
                d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w2), _mm256_sign_epi8(x8, w2)), ones16);
                d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w3), _mm256_sign_epi8(x8, w3)), ones16);
            }
            __m128i dots = hsum4_256(d0, d1, d2, d3);
            if constexpr (USE_VNNI) dots = _mm_sub_epi32(dots, _mm_set1_epi32(sp[blk]));
            acc = _mm_fmadd_ps(_mm_cvtepi32_ps(dots), _mm_mul_ps(sc, _mm_set1_ps(xdp[blk])), acc);
        }
    }
    _mm_storeu_ps(out4, acc);
}

// Multi-token (m = 2..16) IQ4_XS GU kernel: unpacks w0..w3 ONCE across ALL m tokens (L1-resident acc!)
template <bool USE_VNNI>
static Q4_NOINLINE void eval_gu_tile4_multi(const CpuGuTile4& __restrict T,
                                                     const int8_t* const* __restrict x_ptrs,
                                                     const float* const* __restrict xd_ptrs,
                                                     const int32_t* const* __restrict s127_ptrs,
                                                     int m, float out_m[][32], int k4_off) {
    __m128i l128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(USE_VNNI ? (const void*)kIQ4NL_U8 : (const void*)kIQ4NL_S8));
    __m256i lut = _mm256_set_m128i(l128, l128);
    __m256i m0f = _mm256_set1_epi8(0x0F);
    __m256i ones16 = _mm256_set1_epi16(1);
    __m256i z = _mm256_setzero_si256();

    alignas(64) __m128 acc[CpuColdMoeEngine::kMaxGangM];
    for (int t = 0; t < m; ++t) acc[t] = _mm_setzero_ps();

    for (int sb = 0; sb < 8; ++sb) {
        const __m128 d_sb = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(T.d[sb])));
        const int blk0 = sb * 8;
        for (int ib = 0; ib < 8; ++ib) {
            const int blk = blk0 + ib;
            const uint8_t* qp = T.qs[blk];
            __m128i r0 = _mm_load_si128(reinterpret_cast<const __m128i*>(qp));
            __m128i r1 = _mm_load_si128(reinterpret_cast<const __m128i*>(qp + 16));
            __m128i r2 = _mm_load_si128(reinterpret_cast<const __m128i*>(qp + 32));
            __m128i r3 = _mm_load_si128(reinterpret_cast<const __m128i*>(qp + 48));
            __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r0, 4), r0), m0f));
            __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r1, 4), r1), m0f));
            __m256i w2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r2, 4), r2), m0f));
            __m256i w3 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r3, 4), r3), m0f));

            __m128i ls32 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int32_t*>(T.ls[blk])));
            __m128 sc = _mm_mul_ps(d_sb, _mm_cvtepi32_ps(ls32));
            const int off = blk * 32;

            for (int t = 0; t < m; ++t) {
                __m256i x8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_ptrs[t] + off));
                __m256i d0, d1, d2, d3;
                if constexpr (USE_VNNI) {
                    d0 = q4_dpbusd_avx(z, w0, x8);
                    d1 = q4_dpbusd_avx(z, w1, x8);
                    d2 = q4_dpbusd_avx(z, w2, x8);
                    d3 = q4_dpbusd_avx(z, w3, x8);
                } else {
                    d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x8, w0)), ones16);
                    d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x8, w1)), ones16);
                    d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w2), _mm256_sign_epi8(x8, w2)), ones16);
                    d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w3), _mm256_sign_epi8(x8, w3)), ones16);
                }
                __m128i dots = hsum4_256(d0, d1, d2, d3);
                if constexpr (USE_VNNI) dots = _mm_sub_epi32(dots, _mm_set1_epi32(s127_ptrs[t][blk]));
                acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(dots), _mm_mul_ps(sc, _mm_set1_ps(xd_ptrs[t][blk])), acc[t]);
            }
        }
    }
    for (int t = 0; t < m; ++t) _mm_storeu_ps(out_m[t] + k4_off, acc[t]);
}

// Dedicated ultra-lean m=1 Q4_K DN kernel (zero spills, 1x cross-lane op!)
template <bool USE_VNNI>
static Q4_NOINLINE void eval_dn_range_m1(const CpuDnTile4* __restrict dn_exp,
                                                  const CpuDnBlk* __restrict xb,
                                                  float* __restrict y_out,
                                                  int t4_start, int t4_end) {
    __m256i m0f = _mm256_set1_epi8(0x0F);
    __m256i ones16 = _mm256_set1_epi16(1);
    __m256i z = _mm256_setzero_si256();

    for (int t4 = t4_start; t4 < t4_end; ++t4) {
        if (t4 + 2 < t4_end) {
            const char* np = reinterpret_cast<const char*>(&dn_exp[t4 + 2]);
            _mm_prefetch(np + 0,    _MM_HINT_T0);
            _mm_prefetch(np + 256,  _MM_HINT_T0);
            _mm_prefetch(np + 512,  _MM_HINT_T0);
            _mm_prefetch(np + 768,  _MM_HINT_T0);
            _mm_prefetch(np + 1024, _MM_HINT_T0);
        }
        const CpuDnTile4& T = dn_exp[t4];
        __m128 acc = _mm_setzero_ps();
        for (int sb = 0; sb < 2; ++sb) {
            const __m128 d_sb  = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(T.d[sb])));
            const __m128 dm_sb = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(T.dm[sb])));
            const int blk0 = sb * 8;
            for (int ib = 0; ib < 8; ++ib) {
                const int blk = blk0 + ib;
                const uint8_t* qp = T.qs[blk];
                __m128i r0 = _mm_load_si128(reinterpret_cast<const __m128i*>(qp));
                __m128i r1 = _mm_load_si128(reinterpret_cast<const __m128i*>(qp + 16));
                __m128i r2 = _mm_load_si128(reinterpret_cast<const __m128i*>(qp + 32));
                __m128i r3 = _mm_load_si128(reinterpret_cast<const __m128i*>(qp + 48));
                __m256i q0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r0, 4), r0), m0f);
                __m256i q1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r1, 4), r1), m0f);
                __m256i q2 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r2, 4), r2), m0f);
                __m256i q3 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r3, 4), r3), m0f);

                __m128 sc = _mm_mul_ps(d_sb,  _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int32_t*>(T.sc[blk])))));
                __m128 mn = _mm_mul_ps(dm_sb, _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int32_t*>(T.mn[blk])))));

                const CpuDnBlk& b = xb[blk];
                __m256i x8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b.q));
                __m256i d0, d1, d2, d3;
                if constexpr (USE_VNNI) {
                    d0 = q4_dpbusd_avx(z, q0, x8);
                    d1 = q4_dpbusd_avx(z, q1, x8);
                    d2 = q4_dpbusd_avx(z, q2, x8);
                    d3 = q4_dpbusd_avx(z, q3, x8);
                } else {
                    d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, x8), ones16);
                    d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x8), ones16);
                    d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x8), ones16);
                    d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, x8), ones16);
                }
                __m128i dots = hsum4_256(d0, d1, d2, d3);
                acc = _mm_fmadd_ps(_mm_cvtepi32_ps(dots), _mm_mul_ps(sc, _mm_set1_ps(b.d)), acc);
                acc = _mm_fnmadd_ps(mn, _mm_set1_ps(b.s), acc);
            }
        }
        _mm_storeu_ps(y_out + t4 * 4, acc);
    }
}

// Multi-token (m = 2..16) Q4_K DN kernel: unpacks q0..q3 ONCE across ALL m tokens!
template <bool USE_VNNI>
static Q4_NOINLINE void eval_dn_range_multi(const CpuDnTile4* __restrict dn_exp,
                                                     const CpuDnBlk* const* __restrict xb_ptrs,
                                                     float* const* __restrict y_ptrs,
                                                     int m, int t4_start, int t4_end) {
    __m256i m0f = _mm256_set1_epi8(0x0F);
    __m256i ones16 = _mm256_set1_epi16(1);
    __m256i z = _mm256_setzero_si256();
    alignas(64) __m128 acc[CpuColdMoeEngine::kMaxGangM];

    for (int t4 = t4_start; t4 < t4_end; ++t4) {
        if (t4 + 2 < t4_end) {
            const char* np = reinterpret_cast<const char*>(&dn_exp[t4 + 2]);
            _mm_prefetch(np + 0,   _MM_HINT_T0);
            _mm_prefetch(np + 512, _MM_HINT_T0);
        }
        const CpuDnTile4& T = dn_exp[t4];
        for (int t = 0; t < m; ++t) acc[t] = _mm_setzero_ps();

        for (int sb = 0; sb < 2; ++sb) {
            const __m128 d_sb  = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(T.d[sb])));
            const __m128 dm_sb = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(T.dm[sb])));
            const int blk0 = sb * 8;
            for (int ib = 0; ib < 8; ++ib) {
                const int blk = blk0 + ib;
                const uint8_t* qp = T.qs[blk];
                __m128i r0 = _mm_load_si128(reinterpret_cast<const __m128i*>(qp));
                __m128i r1 = _mm_load_si128(reinterpret_cast<const __m128i*>(qp + 16));
                __m128i r2 = _mm_load_si128(reinterpret_cast<const __m128i*>(qp + 32));
                __m128i r3 = _mm_load_si128(reinterpret_cast<const __m128i*>(qp + 48));
                __m256i q0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r0, 4), r0), m0f);
                __m256i q1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r1, 4), r1), m0f);
                __m256i q2 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r2, 4), r2), m0f);
                __m256i q3 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r3, 4), r3), m0f);

                __m128 sc = _mm_mul_ps(d_sb,  _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int32_t*>(T.sc[blk])))));
                __m128 mn = _mm_mul_ps(dm_sb, _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int32_t*>(T.mn[blk])))));

                for (int t = 0; t < m; ++t) {
                    const CpuDnBlk& b = xb_ptrs[t][blk];
                    __m256i x8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(b.q));
                    __m256i d0, d1, d2, d3;
                    if constexpr (USE_VNNI) {
                        d0 = q4_dpbusd_avx(z, q0, x8);
                        d1 = q4_dpbusd_avx(z, q1, x8);
                        d2 = q4_dpbusd_avx(z, q2, x8);
                        d3 = q4_dpbusd_avx(z, q3, x8);
                    } else {
                        d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, x8), ones16);
                        d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x8), ones16);
                        d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x8), ones16);
                        d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, x8), ones16);
                    }
                    __m128i dots = hsum4_256(d0, d1, d2, d3);
                    acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(dots), _mm_mul_ps(sc, _mm_set1_ps(b.d)), acc[t]);
                    acc[t] = _mm_fnmadd_ps(mn, _mm_set1_ps(b.s), acc[t]);
                }
            }
        }
        const int ro = t4 * 4;
        for (int t = 0; t < m; ++t) _mm_storeu_ps(y_ptrs[t] + ro, acc[t]);
    }
}

// Exact SwiGLU + AVX2-vectorized Q8_1 quantization into 1 cache-line-isolated CpuDnBlk!
static Q4_FORCEINLINE void swiglu_quant32(const float g[32], const float u[32], CpuDnBlk& out) {
    alignas(32) float v[32];
    for (int k = 0; k < 32; ++k) {
        v[k] = (g[k] / (1.0f + std::exp(-g[k]))) * u[k];
    }
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 v0 = _mm256_load_ps(v);
    __m256 v1 = _mm256_load_ps(v + 8);
    __m256 v2 = _mm256_load_ps(v + 16);
    __m256 v3 = _mm256_load_ps(v + 24);
    __m256 mx = _mm256_max_ps(
        _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1)),
        _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3)));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const float amax = _mm_cvtss_f32(m4);

    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const __m256 vid = _mm256_set1_ps(inv_d);
    const __m256i lo = _mm256_set1_epi32(-127);
    const __m256i hi = _mm256_set1_epi32(127);

    __m256i q0 = _mm256_max_epi32(lo, _mm256_min_epi32(hi, _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid))));
    __m256i q1 = _mm256_max_epi32(lo, _mm256_min_epi32(hi, _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid))));
    __m256i q2 = _mm256_max_epi32(lo, _mm256_min_epi32(hi, _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid))));
    __m256i q3 = _mm256_max_epi32(lo, _mm256_min_epi32(hi, _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid))));

    __m256i sum8 = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
    __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(sum8), _mm256_extracti128_si256(sum8, 1));
    sum4 = _mm_add_epi32(sum4, _mm_shuffle_epi32(sum4, _MM_SHUFFLE(1, 0, 3, 2)));
    sum4 = _mm_add_epi32(sum4, _mm_shuffle_epi32(sum4, _MM_SHUFFLE(2, 3, 0, 1)));
    const int qsum = _mm_cvtsi128_si32(sum4);

    __m128i p01 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
    __m128i p23 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
    __m128i p45 = _mm_packs_epi32(_mm256_castsi256_si128(q2), _mm256_extracti128_si256(q2, 1));
    __m128i p67 = _mm_packs_epi32(_mm256_castsi256_si128(q3), _mm256_extracti128_si256(q3, 1));
    _mm_store_si128(reinterpret_cast<__m128i*>(out.q),      _mm_packs_epi16(p01, p23));
    _mm_store_si128(reinterpret_cast<__m128i*>(out.q + 16), _mm_packs_epi16(p45, p67));
    out.d = d;
    out.s = d * (float)qsum;
}

CpuColdMoeEngine::~CpuColdMoeEngine() {
    destroy();
}

void CpuColdMoeEngine::destroy() {
    if (started_) {
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            hot_.store(true, std::memory_order_release);
        }
        wake_cv_.notify_all();
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            pf_hot_.store(true, std::memory_order_release);
        }
        pf_cv_.notify_all();
        if (coord_thread_.joinable()) coord_thread_.join();
        for (auto& t : pcore_threads_) if (t.joinable()) t.join();
        for (auto& t : ecore_threads_) if (t.joinable()) t.join();
        pcore_threads_.clear();
        ecore_threads_.clear();
        started_ = false;
        if (stat_reqs_ > 0 && std::getenv("QWEN4_CPU_MOE_STATS")) {
            std::fprintf(stderr, "[cpu_moe] reqs=%llu pairs=%llu groups=%llu cpu_ms=%.2f (%.1f us/grp) | pf_reqs=%llu pf_ms=%.2f (%.2f ms/req)\n",
                         (unsigned long long)stat_reqs_, (unsigned long long)stat_pairs_, (unsigned long long)stat_groups_,
                         stat_cpu_ns_ * 1e-6, (stat_cpu_ns_ * 1e-3) / std::max<uint64_t>(1, stat_groups_),
                         (unsigned long long)stat_pf_reqs_, stat_pf_ns_ * 1e-6, (stat_pf_ns_ * 1e-6) / std::max<uint64_t>(1, stat_pf_reqs_));
        }
    }
    if (gu_tiles_) { q4_aligned_free(gu_tiles_); gu_tiles_ = nullptr; }
    if (dn_tiles_) { q4_aligned_free(dn_tiles_); dn_tiles_ = nullptr; }
    mb_ = nullptr;
    n_cold_tot_ = 0;
    ram_bytes_ = 0;
}

bool CpuColdMoeEngine::host_has_avx_vnni() {
#if Q4_HAS_AVXVNNI
#ifdef _MSC_VER
    int ci[4] = {};
    __cpuidex(ci, 7, 1);
    return ((ci[0] & (1 << 4)) != 0);
#else
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx)) return ((eax & (1u << 4)) != 0);
    return false;
#endif
#else
    return false;
#endif
}

bool CpuColdMoeEngine::init(CpuMoeMailbox* h_mailbox, const std::vector<uint8_t>& is_ram_cold, std::string& err) {
    destroy();
    mb_ = h_mailbox;
    last_seq_ = 0;

    has_vnni_ = host_has_avx_vnni();

    // Discover physical P-cores (8P for zero-straggler decode) + up to 8 E-cores (for 16C compute-bound prefill!)
    pcore_masks_.clear();
    ecore_masks_.clear();
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<uint8_t> buf(len);
    std::vector<uint64_t> pcores, ecores, allcores;
    if (len > 0 && GetLogicalProcessorInformationEx(RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
        for (DWORD off = 0; off < len; ) {
            auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
            uint64_t mask = (uint64_t)info->Processor.GroupMask[0].Mask;
            uint64_t lowest = mask & (~mask + 1ULL);
            if (lowest) {
                allcores.push_back(lowest);
                if (info->Processor.EfficiencyClass > 0) pcores.push_back(lowest);
                else ecores.push_back(lowest);
            }
            off += info->Size;
        }
    }
    if (!pcores.empty()) {
        if (pcores.size() > 8) pcores.resize(8);
        pcore_masks_ = pcores;
        // Keep at least 4 E-cores headroom; give E-core workers the FULL E-core group mask
        // (never hard-pin to a single E-core bit, which triggers 4.75s Windows BalanceSetManager starvation!)
        uint64_t all_ecore_mask = 0ULL;
        for (uint64_t m : ecores) all_ecore_mask |= m;
        size_t max_e = (ecores.size() > 4) ? std::min<size_t>(8, ecores.size() - 4) : 0;
        for (size_t i = 0; i < max_e; ++i) ecore_masks_.push_back(all_ecore_mask);
    } else {
        size_t cap = std::min<size_t>(8, allcores.size());
        if (cap == 0) pcore_masks_.push_back(1ULL);
        else pcore_masks_.assign(allcores.begin(), allcores.begin() + cap);
    }
#else
    unsigned int hc = std::max(1u, std::thread::hardware_concurrency());
    unsigned int np = std::min(8u, hc);
    for (unsigned int c = 0; c < np; ++c) pcore_masks_.push_back((uint64_t)c);
    unsigned int ne = (hc > np + 2) ? std::min(8u, hc - np - 2) : 0u;
    for (unsigned int c = 0; c < ne; ++c) ecore_masks_.push_back((uint64_t)(np + c));
#endif
    n_threads_ = (int)pcore_masks_.size();
    n_ecores_  = (int)ecore_masks_.size();

    n_cold_tot_ = 0;
    for (int l = 0; l < kL; ++l) {
        for (int e = 0; e < kNExp; ++e) {
            if (is_ram_cold[(size_t)l * kNExp + e]) {
                slot_of_[l][e] = n_cold_tot_++;
            } else {
                slot_of_[l][e] = -1;
            }
        }
    }
    if (n_cold_tot_ == 0) return true;

    const size_t gu_bytes = (size_t)n_cold_tot_ * kGuTilesPerExp * sizeof(CpuGuTile4);
    const size_t dn_bytes = (size_t)n_cold_tot_ * kDnTilesPerExp * sizeof(CpuDnTile4);
    gu_tiles_ = reinterpret_cast<CpuGuTile4*>(q4_aligned_alloc(gu_bytes, 64));
    dn_tiles_ = reinterpret_cast<CpuDnTile4*>(q4_aligned_alloc(dn_bytes, 64));
    if (!gu_tiles_ || !dn_tiles_) {
        err = "Failed allocating CPU AVX-VNNI cold expert slabs";
        destroy();
        return false;
    }
    ram_bytes_ = gu_bytes + dn_bytes;
    return true;
}

void CpuColdMoeEngine::ingest_cold_expert(int l, int e,
                                          const uint8_t* sm75_gu_blob, size_t gu_meta_off,
                                          const uint8_t* sm75_dn_blob, size_t dn_meta_off) {
    const int slot = slot_of_[l][e];
    if (slot < 0) return;

    {
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(sm75_gu_blob);
        const Iq4xsMetaTile* meta = reinterpret_cast<const Iq4xsMetaTile*>(sm75_gu_blob + gu_meta_off);
        CpuGuTile4* dst_exp = gu_tiles_ + (size_t)slot * kGuTilesPerExp;
        constexpr int nblk32 = kD / 32;
        constexpr int nsb256 = kD / 256;

        for (int gt = 0; gt < 128; ++gt) {
            for (int is_up = 0; is_up < 2; ++is_up) {
                const int t4     = is_up * 128 + gt;
                const int r_base = t4 * 4;
                const int g_tile = r_base >> 4;
                const int half_t = (r_base >> 3) & 1;
                const int grp0   = r_base & 7;
                CpuGuTile4& out  = dst_exp[(size_t)gt * 2 + is_up];
                for (int sb = 0; sb < nsb256; ++sb) {
                    const Iq4xsMetaTile& mt = meta[(size_t)g_tile * nsb256 + sb];
                    for (int r = 0; r < 4; ++r) {
                        const int grp = grp0 + r;
                        out.d[sb][r] = half_t ? mt.d1[grp] : mt.d0[grp];
                        const int8_t* ls_src = half_t ? mt.ls1[grp] : mt.ls0[grp];
                        for (int ib = 0; ib < 8; ++ib) {
                            const int blk = sb * 8 + ib;
                            out.ls[blk][r] = ls_src[ib];
                            const size_t tb = (size_t)g_tile * nblk32 + blk;
                            const uint32_t* blk_in = qs32 + tb * 64;
                            uint8_t q[32];
                            for (int sub = 0; sub < 4; ++sub) {
                                const int lane = grp * 4 + sub;
                                const uint32_t pk = blk_in[lane * 2 + half_t];
                                const int k0 = 4 * sub;
                                const int k1 = 16 + 4 * sub;
                                q[k0 + 0] = (uint8_t)(pk & 15u);
                                q[k0 + 1] = (uint8_t)((pk >> 4) & 15u);
                                q[k0 + 2] = (uint8_t)((pk >> 8) & 15u);
                                q[k0 + 3] = (uint8_t)((pk >> 12) & 15u);
                                q[k1 + 0] = (uint8_t)((pk >> 16) & 15u);
                                q[k1 + 1] = (uint8_t)((pk >> 20) & 15u);
                                q[k1 + 2] = (uint8_t)((pk >> 24) & 15u);
                                q[k1 + 3] = (uint8_t)((pk >> 28) & 15u);
                            }
                            uint8_t* dst_q = out.qs[blk] + r * 16;
                            for (int j = 0; j < 16; ++j) {
                                dst_q[j] = (uint8_t)((q[j] & 15u) | ((q[16 + j] & 15u) << 4));
                            }
                        }
                    }
                }
            }
        }
    }

    {
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(sm75_dn_blob);
        const Q4kMetaTile* meta = reinterpret_cast<const Q4kMetaTile*>(sm75_dn_blob + dn_meta_off);
        CpuDnTile4* dst_exp = dn_tiles_ + (size_t)slot * kDnTilesPerExp;
        constexpr int nblk32 = kI / 32;
        constexpr int nsb256 = kI / 256;

        for (int t4 = 0; t4 < 512; ++t4) {
            const int r_base = t4 * 4;
            const int g_tile = r_base >> 4;
            const int half_t = (r_base >> 3) & 1;
            const int grp0   = r_base & 7;
            CpuDnTile4& out  = dst_exp[t4];
            std::memset(out.pad, 0, sizeof(out.pad));
            for (int sb = 0; sb < nsb256; ++sb) {
                const Q4kMetaTile& mt = meta[(size_t)g_tile * nsb256 + sb];
                for (int r = 0; r < 4; ++r) {
                    const int grp = grp0 + r;
                    out.d[sb][r]  = half_t ? mt.d1[grp]  : mt.d0[grp];
                    out.dm[sb][r] = half_t ? mt.dm1[grp] : mt.dm0[grp];
                    const uint8_t* sc_src = half_t ? mt.sc1[grp] : mt.sc0[grp];
                    const uint8_t* mn_src = half_t ? mt.m1[grp]  : mt.m0[grp];
                    for (int ib = 0; ib < 8; ++ib) {
                        const int blk = sb * 8 + ib;
                        out.sc[blk][r] = sc_src[ib];
                        out.mn[blk][r] = mn_src[ib];
                        const size_t tb = (size_t)g_tile * nblk32 + blk;
                        const uint32_t* blk_in = qs32 + tb * 64;
                        uint8_t* dst_q = out.qs[blk] + r * 16;
                        for (int sub = 0; sub < 4; ++sub) {
                            const int lane = grp * 4 + sub;
                            const uint32_t pk = blk_in[lane * 2 + half_t];
                            std::memcpy(dst_q + 4 * sub, &pk, 4);
                        }
                    }
                }
            }
        }
    }
}

void CpuColdMoeEngine::start_workers() {
    if (started_ || n_cold_tot_ == 0 || !mb_) return;
    stop_.store(false, std::memory_order_release);
    hot_.store(false, std::memory_order_release);
    pf_hot_.store(false, std::memory_order_release);
    job_gen_.store(0, std::memory_order_release);
    pf_e_gate_.store(0ULL, std::memory_order_release);
    pf_e_seq_ = 0ULL;
    job_done_.store(0, std::memory_order_release);
    threads_ready_.store(0, std::memory_order_release);
    started_ = true;

    for (int ti = 1; ti < n_threads_; ++ti) {
        pcore_threads_.emplace_back(&CpuColdMoeEngine::pcore_worker_loop, this, ti);
    }
    for (int ei = 0; ei < n_ecores_; ++ei) {
        ecore_threads_.emplace_back(&CpuColdMoeEngine::ecore_worker_loop, this, ei);
    }
    coord_thread_ = std::thread(&CpuColdMoeEngine::coordinator_loop, this);
    const int expected = n_threads_ + n_ecores_;
    while (threads_ready_.load(std::memory_order_acquire) < expected) _mm_pause();
    std::fprintf(stderr, "[qwen4-sm75] v9.5 v4 CPU+GPU Cold-Expert Co-Exec READY: %dP decode / %dP+%dE prefill (%s, %.2f GiB RAM, 0 PCIe weight reads!)\n",
                 n_threads_, n_threads_, n_ecores_,
                 has_vnni_ ? "256b-hsum VEX AVX-VNNI" : "AVX2 + F16C", ram_bytes_ / 1073741824.0);
}

void CpuColdMoeEngine::begin_step() {
    if (!started_) return;
    in_flight_.fetch_add(1, std::memory_order_seq_cst);
    if (hot_.load(std::memory_order_seq_cst)) return;
    {
        std::lock_guard<std::mutex> lk(wake_mu_);
        hot_.store(true, std::memory_order_seq_cst);
    }
    wake_cv_.notify_all();
}

void CpuColdMoeEngine::end_step() {
    if (!started_) return;
    in_flight_.fetch_sub(1, std::memory_order_seq_cst);
}

void CpuColdMoeEngine::begin_prefill() {
    if (!started_ || n_ecores_ <= 0) return;
    pf_in_flight_.fetch_add(1, std::memory_order_seq_cst);
    if (pf_hot_.load(std::memory_order_seq_cst)) return;
    {
        std::lock_guard<std::mutex> lk(pf_mu_);
        pf_hot_.store(true, std::memory_order_seq_cst);
    }
    pf_cv_.notify_all();
}

void CpuColdMoeEngine::end_prefill() {
    if (!started_ || n_ecores_ <= 0) return;
    if (pf_in_flight_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
        std::lock_guard<std::mutex> lk(pf_mu_);
        pf_hot_.store(false, std::memory_order_seq_cst);
        if (pf_in_flight_.load(std::memory_order_seq_cst) > 0) {
            pf_hot_.store(true, std::memory_order_seq_cst);
        }
    }
}

static void exec_gu_swiglu_range(const CpuGuTile4* gu_exp, const CpuMoeMailbox* mb,
                                 const int32_t tok_s127[CpuMoeMailbox::kMaxT][64],
                                 const int* p_idx, int m, int blk_start, int blk_end,
                                 CpuDnBlk dn_blk[CpuColdMoeEngine::kMaxGangM][16],
                                 bool use_vnni) {
    if (m == 1) {
        const int lt = mb->pair_ltok[p_idx[0]];
        const int8_t*  xp  = mb->x_dp + (size_t)lt * CpuMoeMailbox::kD;
        const float*   xdp = mb->x_d  + (size_t)lt * CpuMoeMailbox::kNBlk;
        const int32_t* sp  = tok_s127[lt];
        alignas(32) float gbuf[32], ubuf[32];
        for (int blk32 = blk_start; blk32 < blk_end; ++blk32) {
            for (int k4 = 0; k4 < 8; ++k4) {
                const int gt = blk32 * 8 + k4;
                if (use_vnni) {
                    eval_gu_tile4_m1<true>(gu_exp[(size_t)gt * 2 + 0], xp, xdp, sp, gbuf + k4 * 4);
                    eval_gu_tile4_m1<true>(gu_exp[(size_t)gt * 2 + 1], xp, xdp, sp, ubuf + k4 * 4);
                } else {
                    eval_gu_tile4_m1<false>(gu_exp[(size_t)gt * 2 + 0], xp, xdp, sp, gbuf + k4 * 4);
                    eval_gu_tile4_m1<false>(gu_exp[(size_t)gt * 2 + 1], xp, xdp, sp, ubuf + k4 * 4);
                }
            }
            swiglu_quant32(gbuf, ubuf, dn_blk[0][blk32]);
        }
        return;
    }

    const int8_t*  xp_all[CpuColdMoeEngine::kMaxGangM];
    const float*   xdp_all[CpuColdMoeEngine::kMaxGangM];
    const int32_t* sp_all[CpuColdMoeEngine::kMaxGangM];
    for (int t = 0; t < m; ++t) {
        const int lt = mb->pair_ltok[p_idx[t]];
        xp_all[t]  = mb->x_dp + (size_t)lt * CpuMoeMailbox::kD;
        xdp_all[t] = mb->x_d  + (size_t)lt * CpuMoeMailbox::kNBlk;
        sp_all[t]  = tok_s127[lt];
    }

    alignas(32) float gbuf[CpuColdMoeEngine::kMaxGangM][32];
    alignas(32) float ubuf[CpuColdMoeEngine::kMaxGangM][32];
    for (int blk32 = blk_start; blk32 < blk_end; ++blk32) {
        for (int k4 = 0; k4 < 8; ++k4) {
            const int gt = blk32 * 8 + k4;
            if (use_vnni) {
                eval_gu_tile4_multi<true>(gu_exp[(size_t)gt * 2 + 0], xp_all, xdp_all, sp_all, m, gbuf, k4 * 4);
                eval_gu_tile4_multi<true>(gu_exp[(size_t)gt * 2 + 1], xp_all, xdp_all, sp_all, m, ubuf, k4 * 4);
            } else {
                eval_gu_tile4_multi<false>(gu_exp[(size_t)gt * 2 + 0], xp_all, xdp_all, sp_all, m, gbuf, k4 * 4);
                eval_gu_tile4_multi<false>(gu_exp[(size_t)gt * 2 + 1], xp_all, xdp_all, sp_all, m, ubuf, k4 * 4);
            }
        }
        for (int t = 0; t < m; ++t) {
            swiglu_quant32(gbuf[t], ubuf[t], dn_blk[t][blk32]);
        }
    }
}

static void exec_dn_range(const CpuDnTile4* dn_exp, CpuMoeMailbox* mb,
                          const int* p_idx, int m, int t4_start, int t4_end,
                          const CpuDnBlk dn_blk[CpuColdMoeEngine::kMaxGangM][16],
                          bool use_vnni) {
    if (m == 1) {
        float* yp = mb->y_out + (size_t)p_idx[0] * CpuMoeMailbox::kD;
        if (use_vnni) eval_dn_range_m1<true>(dn_exp, dn_blk[0], yp, t4_start, t4_end);
        else          eval_dn_range_m1<false>(dn_exp, dn_blk[0], yp, t4_start, t4_end);
        return;
    }

    const CpuDnBlk* xb_all[CpuColdMoeEngine::kMaxGangM];
    float*          yp_all[CpuColdMoeEngine::kMaxGangM];
    for (int t = 0; t < m; ++t) {
        xb_all[t] = dn_blk[t];
        yp_all[t] = mb->y_out + (size_t)p_idx[t] * CpuMoeMailbox::kD;
    }
    if (use_vnni) eval_dn_range_multi<true>(dn_exp, xb_all, yp_all, m, t4_start, t4_end);
    else          eval_dn_range_multi<false>(dn_exp, xb_all, yp_all, m, t4_start, t4_end);
}

void CpuColdMoeEngine::run_expert_on_thread(int slot, const int* p_idx, int m) {
    const CpuGuTile4* gu_exp = gu_tiles_ + (size_t)slot * kGuTilesPerExp;
    const CpuDnTile4* dn_exp = dn_tiles_ + (size_t)slot * kDnTilesPerExp;
    alignas(64) CpuDnBlk loc_dn_blk[kMaxGangM][kI / 32];

    for (int off = 0; off < m; off += kMaxGangM) {
        const int cur_m = std::min(kMaxGangM, m - off);
        exec_gu_swiglu_range(gu_exp, mb_, tok_s127_, p_idx + off, cur_m, 0, 16, loc_dn_blk, has_vnni_);
        exec_dn_range(dn_exp, mb_, p_idx + off, cur_m, 0, 512, loc_dn_blk, has_vnni_);
    }
}

void CpuColdMoeEngine::run_single_expert_gang(int slot, const int* p_idx, int m) {
    const CpuGuTile4* gu_exp = gu_tiles_ + (size_t)slot * kGuTilesPerExp;
    const CpuDnTile4* dn_exp = dn_tiles_ + (size_t)slot * kDnTilesPerExp;

    for (int off = 0; off < m; off += kMaxGangM) {
        const int cur_m = std::min(kMaxGangM, m - off);

        if (n_threads_ > 1) {
            cur_job_.mode = 1; cur_job_.slot = slot; cur_job_.p_idx = p_idx + off; cur_job_.m = cur_m;
            job_done_.store(0, std::memory_order_relaxed);
            job_gen_.fetch_add(1, std::memory_order_release);
            const int b1 = 16 / n_threads_;
            exec_gu_swiglu_range(gu_exp, mb_, tok_s127_, p_idx + off, cur_m, 0, b1, gang_dn_blk_, has_vnni_);
            uint32_t wspins = 0;
            while (job_done_.load(std::memory_order_acquire) < n_threads_ - 1) {
                _mm_pause();
                if ((++wspins & 0xFFFFu) == 0u) std::this_thread::yield();
                if ((wspins & 0x3FFFFu) == 0u) wake_cv_.notify_all();
            }
        } else {
            exec_gu_swiglu_range(gu_exp, mb_, tok_s127_, p_idx + off, cur_m, 0, 16, gang_dn_blk_, has_vnni_);
        }

        if (n_threads_ > 1) {
            cur_job_.mode = 2; cur_job_.slot = slot; cur_job_.p_idx = p_idx + off; cur_job_.m = cur_m;
            job_done_.store(0, std::memory_order_relaxed);
            job_gen_.fetch_add(1, std::memory_order_release);
            const int d1 = 512 / n_threads_;
            exec_dn_range(dn_exp, mb_, p_idx + off, cur_m, 0, d1, gang_dn_blk_, has_vnni_);
            uint32_t wspins = 0;
            while (job_done_.load(std::memory_order_acquire) < n_threads_ - 1) {
                _mm_pause();
                if ((++wspins & 0xFFFFu) == 0u) std::this_thread::yield();
                if ((wspins & 0x3FFFFu) == 0u) wake_cv_.notify_all();
            }
        } else {
            exec_dn_range(dn_exp, mb_, p_idx + off, cur_m, 0, 512, gang_dn_blk_, has_vnni_);
        }
    }
}

void CpuColdMoeEngine::process_mailbox_request() {
    const int layer   = mb_->layer;
    const int n_pairs = mb_->n_pairs;
    const int n_toks  = mb_->n_toks;
    if (n_pairs <= 0 || layer < 0 || layer >= kL) return;

    // Fast T=1 / single-pair path (zero grouping overhead, strictly 8 P-cores!)
    if (n_pairs == 1) {
        stat_reqs_++; stat_pairs_ += 1; stat_groups_ += 1;
        if (has_vnni_) {
            const int8_t* xp = mb_->x_dp;
            for (int b = 0; b < 64; ++b) tok_s127_[0][b] = sum127_block32(xp + b * 32, true);
        }
        const int p0 = 0;
        const int slot = slot_of_[layer][mb_->pair_exp[0]];
        if (slot >= 0) run_single_expert_gang(slot, &p0, 1);
        return;
    }

    int grp_slot[256], grp_off[256], grp_cnt[256];
    int exp_to_g[256];
    int n_groups = 0;
    for (int i = 0; i < 256; ++i) exp_to_g[i] = -1;
    for (int p = 0; p < n_pairs; ++p) {
        const int e = mb_->pair_exp[p];
        int g = exp_to_g[e];
        if (g < 0) {
            g = n_groups++;
            exp_to_g[e] = g;
            grp_slot[g] = slot_of_[layer][e];
            grp_cnt[g]  = 0;
        }
        grp_cnt[g]++;
    }
    int cur = 0;
    for (int g = 0; g < n_groups; ++g) { grp_off[g] = cur; cur += grp_cnt[g]; grp_cnt[g] = 0; }
    int grp_pairs[CpuMoeMailbox::kMaxPairs];
    for (int p = 0; p < n_pairs; ++p) {
        const int g = exp_to_g[mb_->pair_exp[p]];
        grp_pairs[grp_off[g] + (grp_cnt[g]++)] = p;
    }
    stat_reqs_++; stat_pairs_ += (uint64_t)n_pairs; stat_groups_ += (uint64_t)n_groups;

    // Split any heavy cold expert (m > 6) into balanced fine-grained tasks (m <= 6) for 16-core LPT prefill!
    PfTask tasks[1024];
    int n_tasks = 0;
    constexpr int kChunkM = 6;
    for (int g = 0; g < n_groups; ++g) {
        const int sl = grp_slot[g];
        if (sl < 0) continue;
        const int m_tot = grp_cnt[g];
        const int off0  = grp_off[g];
        const int n_ch  = (m_tot + kChunkM - 1) / kChunkM;
        if (m_tot <= kChunkM || n_tasks + n_ch + 256 >= 1024) {
            if (n_tasks < 1024) tasks[n_tasks++] = {sl, off0, m_tot};
        } else {
            int pos = 0;
            for (int c = 0; c < n_ch; ++c) {
                const int cm = (m_tot - pos + (n_ch - c) - 1) / (n_ch - c);
                tasks[n_tasks++] = {sl, off0 + pos, cm};
                pos += cm;
            }
        }
    }

    if (n_tasks < n_threads_ || n_threads_ == 1) {
        if (has_vnni_) {
            for (int lt = 0; lt < n_toks; ++lt) {
                const int8_t* xp = mb_->x_dp + (size_t)lt * kD;
                for (int b = 0; b < 64; ++b) tok_s127_[lt][b] = sum127_block32(xp + b * 32, true);
            }
        }
        for (int g = 0; g < n_groups; ++g) {
            if (grp_slot[g] >= 0) run_single_expert_gang(grp_slot[g], grp_pairs + grp_off[g], grp_cnt[g]);
        }
    } else {
        // LPT descending sort by m -> heaviest tasks first, tiny m=1 tasks last!
        std::sort(tasks, tasks + n_tasks, [](const PfTask& a, const PfTask& b) { return a.m > b.m; });

        const bool use_ecores = (n_ecores_ > 0 && pf_hot_.load(std::memory_order_acquire)
                                 && n_toks >= 96 && n_tasks >= 2 * n_threads_);
        const int e_limit = use_ecores ? std::max(0, n_tasks - std::max(4, n_threads_ / 2)) : 0;

        cur_job_.mode      = 3;
        cur_job_.n_toks    = n_toks;
        cur_job_.n_tasks   = n_tasks;
        cur_job_.e_limit   = e_limit;
        cur_job_.tasks     = tasks;
        cur_job_.grp_pairs = grp_pairs;

        s127_done_.store(0, std::memory_order_relaxed);
        pf_next_t_.store(0, std::memory_order_relaxed);
        job_done_.store(0, std::memory_order_relaxed);

        job_gen_.fetch_add(1, std::memory_order_release);

        if (has_vnni_) {
            for (int lt = 0; lt < n_toks; lt += n_threads_) {
                const int8_t* xp = mb_->x_dp + (size_t)lt * kD;
                for (int b = 0; b < 64; ++b) tok_s127_[lt][b] = sum127_block32(xp + b * 32, true);
            }
            s127_done_.fetch_add(1, std::memory_order_release);
            uint32_t sspins = 0;
            while (s127_done_.load(std::memory_order_acquire) < n_threads_) {
                _mm_pause();
                if ((++sspins & 0xFFFFu) == 0u) std::this_thread::yield();
                if ((sspins & 0x3FFFFu) == 0u) wake_cv_.notify_all();
            }
        }
        // Open opt-in E-core gate AFTER tok_s127_ is ready: sleeping/starved E-cores never stall the layer!
        const bool e_gate_open = (use_ecores && e_limit > 0);
        if (e_gate_open) {
            const uint64_t g = ++pf_e_seq_;
            pf_e_gate_.store((g << 16) | 0x8000ULL, std::memory_order_release);
        }
        while (true) {
            int ti = pf_next_t_.fetch_add(1, std::memory_order_relaxed);
            if (ti >= n_tasks) break;
            const PfTask& tk = tasks[ti];
            run_expert_on_thread(tk.slot, grp_pairs + tk.off, tk.m);
        }
        {
            uint32_t jspins = 0;
            while (job_done_.load(std::memory_order_acquire) < n_threads_ - 1) {
                _mm_pause();
                if ((++jspins & 0xFFFFu) == 0u) std::this_thread::yield();
                if ((jspins & 0x3FFFFu) == 0u) wake_cv_.notify_all();
            }
        }
        if (e_gate_open) {
            // Atomically close gate; wait ONLY for E-cores that ALREADY opted in and are running!
            pf_e_gate_.fetch_and(~0x8000ULL, std::memory_order_acq_rel);
            uint32_t espins = 0;
            while ((pf_e_gate_.load(std::memory_order_acquire) & 0x7FFFULL) != 0ULL) {
                _mm_pause();
                if ((++espins & 0xFFFFu) == 0u) std::this_thread::yield();
            }
        }
    }
}

void CpuColdMoeEngine::pcore_worker_loop(int ti) {
#ifdef _WIN32
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)pcore_masks_[ti]);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#else
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET((int)pcore_masks_[ti], &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#endif
    threads_ready_.fetch_add(1, std::memory_order_release);

    uint32_t my_gen = 0;
    while (true) {
        uint32_t g;
        while ((g = job_gen_.load(std::memory_order_acquire)) == my_gen) {
            if (stop_.load(std::memory_order_relaxed)) return;
            if (!hot_.load(std::memory_order_relaxed)) {
                std::unique_lock<std::mutex> lk(wake_mu_);
                wake_cv_.wait(lk, [&]() {
                    return hot_.load(std::memory_order_acquire) || stop_.load(std::memory_order_acquire)
                        || job_gen_.load(std::memory_order_acquire) != my_gen;
                });
                if (stop_.load(std::memory_order_relaxed)) return;
            } else {
                _mm_pause();
            }
        }
        my_gen = g;
        const GangJob& J = cur_job_;
        if (J.mode == 1) {
            const int b0 = (16 * ti) / n_threads_;
            const int b1 = (16 * (ti + 1)) / n_threads_;
            const CpuGuTile4* gu_exp = gu_tiles_ + (size_t)J.slot * kGuTilesPerExp;
            exec_gu_swiglu_range(gu_exp, mb_, tok_s127_, J.p_idx, J.m, b0, b1, gang_dn_blk_, has_vnni_);
        } else if (J.mode == 2) {
            const int d0 = (512 * ti) / n_threads_;
            const int d1 = (512 * (ti + 1)) / n_threads_;
            const CpuDnTile4* dn_exp = dn_tiles_ + (size_t)J.slot * kDnTilesPerExp;
            exec_dn_range(dn_exp, mb_, J.p_idx, J.m, d0, d1, gang_dn_blk_, has_vnni_);
        } else if (J.mode == 3) {
            if (has_vnni_) {
                for (int lt = ti; lt < J.n_toks; lt += n_threads_) {
                    const int8_t* xp = mb_->x_dp + (size_t)lt * kD;
                    for (int b = 0; b < 64; ++b) tok_s127_[lt][b] = sum127_block32(xp + b * 32, true);
                }
                s127_done_.fetch_add(1, std::memory_order_release);
                uint32_t sp = 0;
                while (s127_done_.load(std::memory_order_acquire) < n_threads_) {
                    _mm_pause();
                    if ((++sp & 0xFFFFu) == 0u) std::this_thread::yield();
                }
            }
            while (true) {
                int idx = pf_next_t_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= J.n_tasks) break;
                const PfTask& tk = J.tasks[idx];
                run_expert_on_thread(tk.slot, J.grp_pairs + tk.off, tk.m);
            }
        }
        job_done_.fetch_add(1, std::memory_order_release);
    }
}

void CpuColdMoeEngine::ecore_worker_loop(int ei) {
#ifdef _WIN32
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)ecore_masks_[ei]);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
#else
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET((int)ecore_masks_[ei], &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#endif
    threads_ready_.fetch_add(1, std::memory_order_release);

    uint64_t my_gen = 0ULL;
    while (true) {
        uint64_t gval = 0ULL;
        uint32_t wspins = 0;
        while (true) {
            if (stop_.load(std::memory_order_relaxed)) return;
            gval = pf_e_gate_.load(std::memory_order_acquire);
            const uint64_t g = (gval >> 16);
            if (g != my_gen && (gval & 0x8000ULL) != 0ULL) break;
            if (!pf_hot_.load(std::memory_order_relaxed)) {
                std::unique_lock<std::mutex> lk(pf_mu_);
                pf_cv_.wait(lk, [&]() {
                    if (stop_.load(std::memory_order_acquire) || pf_hot_.load(std::memory_order_acquire)) return true;
                    const uint64_t v = pf_e_gate_.load(std::memory_order_acquire);
                    return (v >> 16) != my_gen && (v & 0x8000ULL) != 0ULL;
                });
                if (stop_.load(std::memory_order_relaxed)) return;
                wspins = 0;
            } else {
                _mm_pause();
                if ((++wspins & 0x3FFFu) == 0u) std::this_thread::yield();
            }
        }
        const uint64_t g = (gval >> 16);
        my_gen = g;
        bool entered = false;
        while ((gval >> 16) == g && (gval & 0x8000ULL) != 0ULL) {
            if (pf_e_gate_.compare_exchange_weak(gval, gval + 1ULL,
                    std::memory_order_acq_rel, std::memory_order_acquire)) {
                entered = true;
                break;
            }
        }
        if (!entered) continue;

        const GangJob& J = cur_job_;
        const int elim = J.e_limit;
        while ((pf_e_gate_.load(std::memory_order_relaxed) & 0x8000ULL) != 0ULL) {
            int idx = pf_next_t_.load(std::memory_order_relaxed);
            while (idx < elim && !pf_next_t_.compare_exchange_weak(idx, idx + 1, std::memory_order_relaxed)) {}
            if (idx >= elim) break;
            const PfTask& tk = J.tasks[idx];
            run_expert_on_thread(tk.slot, J.grp_pairs + tk.off, tk.m);
        }
        pf_e_gate_.fetch_sub(1ULL, std::memory_order_release);
    }
}

void CpuColdMoeEngine::coordinator_loop() {
#ifdef _WIN32
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)pcore_masks_[0]);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#else
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET((int)pcore_masks_[0], &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#endif
    threads_ready_.fetch_add(1, std::memory_order_release);
    auto last_act = std::chrono::steady_clock::now();
    uint32_t idle_spins = 0;

    while (!stop_.load(std::memory_order_relaxed)) {
        if (!hot_.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(wake_mu_);
            wake_cv_.wait(lk, [&]() {
                return hot_.load(std::memory_order_acquire) || in_flight_.load(std::memory_order_acquire) > 0
                    || stop_.load(std::memory_order_acquire);
            });
            if (stop_.load(std::memory_order_relaxed)) break;
            if (!hot_.load(std::memory_order_acquire)) {
                hot_.store(true, std::memory_order_seq_cst);
            }
            last_act = std::chrono::steady_clock::now();
            idle_spins = 0;
        }

        const uint32_t seq = mb_->req_seq;
        q4_rw_barrier();
        if (seq != last_seq_) {
            _mm_lfence();
            last_seq_ = seq;
            auto t0 = std::chrono::steady_clock::now();
            const int nt_req = mb_->n_toks;
            process_mailbox_request();
            auto dt = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
            stat_cpu_ns_ += dt;
            if (nt_req >= 16) { stat_pf_reqs_++; stat_pf_ns_ += dt; }
            _mm_sfence();
            q4_rw_barrier();
            mb_->ack_seq = seq;
            _mm_sfence();
            last_act = std::chrono::steady_clock::now();
            idle_spins = 0;
        } else {
            _mm_pause();
            if ((++idle_spins & 0xFFFFu) == 0u) {
                if (in_flight_.load(std::memory_order_seq_cst) == 0) {
                    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - last_act).count();
                    if (ms >= 50) {
                        std::lock_guard<std::mutex> lk(wake_mu_);
                        hot_.store(false, std::memory_order_seq_cst);
                        if (in_flight_.load(std::memory_order_seq_cst) > 0) {
                            hot_.store(true, std::memory_order_seq_cst);
                            last_act = std::chrono::steady_clock::now();
                        }
                    }
                } else {
                    last_act = std::chrono::steady_clock::now();
                }
            }
        }
    }
}

} // namespace q4sm75
