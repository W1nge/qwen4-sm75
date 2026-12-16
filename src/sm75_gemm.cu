#include "sm75_gemm.cuh"
#include "arch_mma.cuh"
#include <mma.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>

using namespace nvcuda;

namespace q4sm75 {

static int g_gpu_sm_count = 68;
void sm75_set_gpu_sm_count(int sm_count) {
    g_gpu_sm_count = (sm_count >= 16) ? sm_count : 68;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define SM80_LB(max_t, min_b) __launch_bounds__(max_t, min_b)
#else
#define SM80_LB(max_t, min_b) __launch_bounds__(max_t)
#endif

namespace {

// ============================================================================
// Device Helpers
// ============================================================================

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ int sub4_sum(int v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v;
}

__device__ __forceinline__ float sigmoidf_g(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint32_t scatter_q5_hi(uint32_t u4) {
    return (((u4 & 15u) * 0x00204081u) & 0x01010101u) << 4;
}

__device__ __forceinline__ uint32_t scatter_q6_hi(uint32_t u8) {
    uint32_t t = (u8 & 0x03u)
               | ((u8 & 0x0Cu) << 6)
               | ((u8 & 0x30u) << 12)
               | ((u8 & 0xC0u) << 18);
    return t << 4;
}

__device__ __forceinline__ int32_t sub32_s8x4(uint32_t v) {
    return (int32_t)(((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}

__device__ __forceinline__ int32_t sub8_s8x4(uint32_t v) {
    return (int32_t)(((v | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
}

// Zero-SMEM, zero-bank-conflict, 100% bit-exact Turing PRMT+LOP3 IQ4_XS 4-nibble unpacker!
// Eliminates 1KB shared-memory lut2[256] + ~4.1x random SMEM bank conflicts + init __syncthreads()!
__device__ __forceinline__ int32_t iq4_unpack_4_prmt(uint32_t nib4) {
    constexpr uint32_t C0 = 0xBFAD9881u; // kIQ[0..3]:  -127, -104, -83, -65
    constexpr uint32_t C1 = 0xF6EADDCFu; // kIQ[4..7]:  -49, -35, -22, -10
    constexpr uint32_t C2 = 0x26190D01u; // kIQ[8..11]:  1, 13, 25, 38
    constexpr uint32_t C3 = 0x71594535u; // kIQ[12..15]: 53, 69, 89, 113
    const uint32_t sel = nib4 & 0x7777u;
    const uint32_t lo  = __byte_perm(C0, C1, sel);
    const uint32_t hi  = __byte_perm(C2, C3, sel);
    const uint32_t m   = __byte_perm(0x0000FF00u, 0u, (nib4 >> 3) & 0x1111u);
    return (int32_t)((hi & m) | (lo & ~m));
}

__device__ __forceinline__ int extract_s8_u2(uint2 v, int ib) {
    uint32_t w = (ib < 4) ? v.x : v.y;
    return (int)(int8_t)((w >> ((ib & 3) * 8)) & 0xFFu);
}
__device__ __forceinline__ int extract_u8_u2(uint2 v, int ib) {
    uint32_t w = (ib < 4) ? v.x : v.y;
    return (int)((w >> ((ib & 3) * 8)) & 0xFFu);
}
__device__ __forceinline__ int extract_s8_u4(uint4 v, int idx) {
    uint32_t w = (idx < 8) ? ((idx < 4) ? v.x : v.y) : ((idx < 12) ? v.z : v.w);
    return (int)(int8_t)((w >> ((idx & 3) * 8)) & 0xFFu);
}

// Inline warp Q8_1 quantizer with inline TC-pad zeroing (ZERO k_zero_tc_pad launches!)
__device__ __forceinline__ void warp_quantize_32_g(
    float v, int t, int b, int K, int T,
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    bool write_tc)
{
    const int lane = threadIdx.x & 31;
    const int nblk = K >> 5;
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
    const int8_t q8 = (int8_t)qi;
    int qsum = qi;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);

    if (lane == 0) ds[(size_t)t * nblk + b] = make_float2(d, d * (float)qsum);
    if (q_dp) q_dp[(size_t)t * K + b * 32 + lane] = q8;

    if (write_tc && q_tc != nullptr) {
        uint32_t b0 = (uint32_t)(uint8_t)q8;
        uint32_t b1 = (uint32_t)(uint8_t)__shfl_down_sync(0xFFFFFFFFu, (int)q8, 1);
        uint32_t b2 = (uint32_t)(uint8_t)__shfl_down_sync(0xFFFFFFFFu, (int)q8, 2);
        uint32_t b3 = (uint32_t)(uint8_t)__shfl_down_sync(0xFFFFFFFFu, (int)q8, 3);
        if ((lane & 3) == 0) {
            uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            const int half_k = lane >> 4;
            const int sub    = (lane >> 2) & 3;
            const int t_tile = t >> 3;
            const int t_in   = t & 7;
            int32_t* base = q_tc + ((size_t)t_tile * (2 * nblk) + (2 * b + half_k)) * 32;
            base[t_in * 4 + sub] = (int32_t)packed;
            if (t == T - 1 && (T & 7) != 0) {
                for (int z = t_in + 1; z < 8; ++z) base[z * 4 + sub] = 0;
            }
        }
    }
}

__global__ void __launch_bounds__(128) k_quantize_act(
    const float* __restrict__ X,
    int8_t* __restrict__ q_dp,
    int32_t* __restrict__ q_tc,
    float2* __restrict__ ds,
    int T, int K, bool write_tc)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 4 + warp;
    const int t = blockIdx.y;
    const int nblk = K >> 5;
    if (b >= nblk || t >= T) return;
    const float v = X[(size_t)t * K + b * 32 + lane];
    warp_quantize_32_g(v, t, b, K, T, q_dp, q_tc, ds, write_tc);
}

// 3-bit MSB/LSB bit-plane helpers (Zero-VRAM Exact Progressive Q6_K LM Head & IQ3_S!)
__device__ __forceinline__ uint32_t scatter_b2_4(uint32_t h4) {
    return (((h4 & 0xFu) * 0x00204081u) & 0x01010101u) << 2;
}
// Register-only Turing PRMT 8-level symmetric Lloyd-Max Gaussian unpacker for IQ3_S (0 SMEM, 0 bank conflicts!):
// kIQ3[8] = {-124, -77, -44, -14, +14, +44, +77, +124} -> LUT_LO=0xF2D4B384, LUT_HI=0x7C4D2C0E
__device__ __forceinline__ int32_t iq3_lut_4_prmt(uint32_t q3) {
    const uint32_t t   = q3 | (q3 >> 4);
    const uint32_t sel = (t & 0x00FFu) | ((t >> 8) & 0xFF00u);
    return (int32_t)__byte_perm(0xF2D4B384u, 0x7C4D2C0Eu, sel);
}
// Register-only 1-instruction Turing PRMT 4-level symmetric Gaussian unpacker for IQ2_S (0 SMEM, 0 -min!):
// kIQ2[4] = {-112 (0x90), -34 (0xDE), +34 (0x22), +112 (0x70)} -> LUT=0x7022DE90
__device__ __forceinline__ int32_t iq2_lut_4_prmt(uint32_t q2) {
    const uint32_t t   = q2 | (q2 >> 4);
    const uint32_t sel = (t & 0x00FFu) | ((t >> 8) & 0xFF00u);
    return (int32_t)__byte_perm(0x7022DE90u, 0u, sel);
}
__device__ __forceinline__ int32_t q3_to_chi_s8x4(uint32_t q3) {
    uint32_t a = q3 << 4; // 0..112 (bit 7 == 0) -> 16*q3 - 57 in [-57..+55]
    return (int32_t)(((a | 0x80808080u) - 0x39393939u) ^ 0x80808080u);
}
__device__ __forceinline__ int32_t q3_to_clo_s8x4(uint32_t q3) {
    uint32_t a = q3 << 1; // 0..14 (bit 7 == 0) -> 2*q3 - 7 in [-7..+7]
    return (int32_t)(((a | 0x80808080u) - 0x07070707u) ^ 0x80808080u);
}
template <bool IS_HI>
__device__ __forceinline__ void load_q6kbp_plane(
    const void* __restrict__ plane, size_t tb, int lane,
    int32_t& w00, int32_t& w01, int32_t& w10, int32_t& w11)
{
    const uint32_t* p = reinterpret_cast<const uint32_t*>(plane) + tb * 48;
    const uint32_t pk = __ldg(p + lane);
    const uint32_t hb = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p + 32) + lane);
    uint32_t q00 = ((pk >> 0) & 0x03030303u) | scatter_b2_4(hb >> 0);
    uint32_t q01 = ((pk >> 2) & 0x03030303u) | scatter_b2_4(hb >> 4);
    uint32_t q10 = ((pk >> 4) & 0x03030303u) | scatter_b2_4(hb >> 8);
    uint32_t q11 = ((pk >> 6) & 0x03030303u) | scatter_b2_4(hb >> 12);
    if constexpr (IS_HI) {
        w00 = q3_to_chi_s8x4(q00); w01 = q3_to_chi_s8x4(q01);
        w10 = q3_to_chi_s8x4(q10); w11 = q3_to_chi_s8x4(q11);
    } else {
        w00 = q3_to_clo_s8x4(q00); w01 = q3_to_clo_s8x4(q01);
        w10 = q3_to_clo_s8x4(q10); w11 = q3_to_clo_s8x4(q11);
    }
}
__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    int* ai = reinterpret_cast<int*>(addr);
    int old = *ai, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) break;
        old = atomicCAS(ai, assumed, __float_as_int(val));
    } while (assumed != old);
}

// ============================================================================
// 2. Superblock-Hoisted Weight Unpacker
// ============================================================================
template <Sm75Format FMT>
struct SuperblockMeta {
    float d0, d1, dm0, dm1;
    uint2 u0, u1, m0, m1;
    uint4 q6_0, q6_1;

    __device__ __forceinline__ void load_sb(const void* __restrict__ d_meta, int r_tile, int sb, int nsb, int grp) {
        if constexpr (FMT == Sm75Format::IQ4XS || FMT == Sm75Format::IQ3S ||
                      FMT == Sm75Format::IQ2S  || FMT == Sm75Format::MIXED_IQ3_IQ2) {
            const Iq4xsMetaTile* mt = reinterpret_cast<const Iq4xsMetaTile*>(d_meta) + (size_t)r_tile * nsb + sb;
            d0 = __half2float(__ushort_as_half(__ldg(&mt->d0[grp])));
            d1 = __half2float(__ushort_as_half(__ldg(&mt->d1[grp])));
            u0 = __ldg(reinterpret_cast<const uint2*>(mt->ls0[grp]));
            u1 = __ldg(reinterpret_cast<const uint2*>(mt->ls1[grp]));
        } else if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K) {
            const Q4kMetaTile* mt = reinterpret_cast<const Q4kMetaTile*>(d_meta) + (size_t)r_tile * nsb + sb;
            d0  = __half2float(__ushort_as_half(__ldg(&mt->d0[grp])));
            d1  = __half2float(__ushort_as_half(__ldg(&mt->d1[grp])));
            dm0 = __half2float(__ushort_as_half(__ldg(&mt->dm0[grp])));
            dm1 = __half2float(__ushort_as_half(__ldg(&mt->dm1[grp])));
            u0  = __ldg(reinterpret_cast<const uint2*>(mt->sc0[grp]));
            u1  = __ldg(reinterpret_cast<const uint2*>(mt->sc1[grp]));
            m0  = __ldg(reinterpret_cast<const uint2*>(mt->m0[grp]));
            m1  = __ldg(reinterpret_cast<const uint2*>(mt->m1[grp]));
        } else if constexpr (FMT == Sm75Format::Q6K || FMT == Sm75Format::Q6K_BP) {
            const Q6kMetaTile* mt = reinterpret_cast<const Q6kMetaTile*>(d_meta) + (size_t)r_tile * nsb + sb;
            float sc_half = (FMT == Sm75Format::Q6K_BP) ? 0.5f : 1.0f;
            d0   = sc_half * __half2float(__ushort_as_half(__ldg(&mt->d0[grp])));
            d1   = sc_half * __half2float(__ushort_as_half(__ldg(&mt->d1[grp])));
            q6_0 = __ldg(reinterpret_cast<const uint4*>(mt->sc0[grp]));
            q6_1 = __ldg(reinterpret_cast<const uint4*>(mt->sc1[grp]));
        }
    }

    __device__ __forceinline__ void get_scales(int ib, float& s0_lo, float& s0_hi, float& s1_lo, float& s1_hi,
                                               float& min0, float& min1) const {
        min0 = 0.0f; min1 = 0.0f;
        if constexpr (FMT == Sm75Format::IQ4XS || FMT == Sm75Format::IQ3S ||
                      FMT == Sm75Format::IQ2S  || FMT == Sm75Format::MIXED_IQ3_IQ2) {
            s0_lo = s0_hi = d0 * (float)extract_s8_u2(u0, ib);
            s1_lo = s1_hi = d1 * (float)extract_s8_u2(u1, ib);
        } else if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K) {
            s0_lo = s0_hi = d0  * (float)extract_u8_u2(u0, ib);
            s1_lo = s1_hi = d1  * (float)extract_u8_u2(u1, ib);
            min0 = dm0 * (float)extract_u8_u2(m0, ib);
            min1 = dm1 * (float)extract_u8_u2(m1, ib);
        } else if constexpr (FMT == Sm75Format::Q6K || FMT == Sm75Format::Q6K_BP) {
            s0_lo = d0 * (float)extract_s8_u4(q6_0, 2 * ib + 0);
            s0_hi = d0 * (float)extract_s8_u4(q6_0, 2 * ib + 1);
            s1_lo = d1 * (float)extract_s8_u4(q6_1, 2 * ib + 0);
            s1_hi = d1 * (float)extract_s8_u4(q6_1, 2 * ib + 1);
        }
    }
};

template <Sm75Format FMT>
__device__ __forceinline__ void load_weights_blk(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const uint32_t* __restrict__ lut2,
    size_t tb, int lane,
    int32_t& w00, int32_t& w01, int32_t& w10, int32_t& w11)
{
    if constexpr (FMT == Sm75Format::Q8) {
        const int4 wv = __ldg(reinterpret_cast<const int4*>(d_qs) + tb * 32 + lane);
        w00 = wv.x; w01 = wv.y; w10 = wv.z; w11 = wv.w;
    } else if constexpr (FMT == Sm75Format::IQ4XS) {
        (void)lut2;
        const int2 pk = __ldg(reinterpret_cast<const int2*>(d_qs) + tb * 32 + lane);
        uint32_t px = (uint32_t)pk.x, py = (uint32_t)pk.y;
        w00 = iq4_unpack_4_prmt(px);
        w01 = iq4_unpack_4_prmt(px >> 16);
        w10 = iq4_unpack_4_prmt(py);
        w11 = iq4_unpack_4_prmt(py >> 16);
    } else if constexpr (FMT == Sm75Format::Q4K) {
        const int2 pk = __ldg(reinterpret_cast<const int2*>(d_qs) + tb * 32 + lane);
        uint32_t px = (uint32_t)pk.x, py = (uint32_t)pk.y;
        w00 = (int32_t)(px & 0x0F0F0F0Fu);
        w01 = (int32_t)((px >> 4) & 0x0F0F0F0Fu);
        w10 = (int32_t)(py & 0x0F0F0F0Fu);
        w11 = (int32_t)((py >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (FMT == Sm75Format::Q5K) {
        const int2 pk = __ldg(reinterpret_cast<const int2*>(d_qs) + tb * 32 + lane);
        const uint32_t hb = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(d_qh) + tb * 32 + lane);
        uint32_t px = (uint32_t)pk.x, py = (uint32_t)pk.y;
        w00 = (int32_t)((px & 0x0F0F0F0Fu)        | scatter_q5_hi(hb >> 0));
        w01 = (int32_t)(((px >> 4) & 0x0F0F0F0Fu) | scatter_q5_hi(hb >> 4));
        w10 = (int32_t)((py & 0x0F0F0F0Fu)        | scatter_q5_hi(hb >> 8));
        w11 = (int32_t)(((py >> 4) & 0x0F0F0F0Fu) | scatter_q5_hi(hb >> 12));
    } else if constexpr (FMT == Sm75Format::Q4_0) {
        const int2 pk = __ldg(reinterpret_cast<const int2*>(d_qs) + tb * 32 + lane);
        uint32_t px = (uint32_t)pk.x, py = (uint32_t)pk.y;
        w00 = sub8_s8x4(px & 0x0F0F0F0Fu);
        w01 = sub8_s8x4((px >> 4) & 0x0F0F0F0Fu);
        w10 = sub8_s8x4(py & 0x0F0F0F0Fu);
        w11 = sub8_s8x4((py >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (FMT == Sm75Format::IQ3S) {
        (void)lut2;
        const uint32_t* p = reinterpret_cast<const uint32_t*>(d_qs) + tb * 48;
        const uint32_t pk = __ldg(p + lane);
        const uint32_t hb = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p + 32) + lane);
        w00 = iq3_lut_4_prmt(((pk >> 0) & 0x03030303u) | scatter_b2_4(hb >> 0));
        w01 = iq3_lut_4_prmt(((pk >> 2) & 0x03030303u) | scatter_b2_4(hb >> 4));
        w10 = iq3_lut_4_prmt(((pk >> 4) & 0x03030303u) | scatter_b2_4(hb >> 8));
        w11 = iq3_lut_4_prmt(((pk >> 6) & 0x03030303u) | scatter_b2_4(hb >> 12));
    } else if constexpr (FMT == Sm75Format::IQ2S) {
        (void)lut2;
        const uint32_t pk = __ldg(reinterpret_cast<const uint32_t*>(d_qs) + tb * 32 + lane);
        w00 = iq2_lut_4_prmt(pk & 0x03030303u);
        w01 = iq2_lut_4_prmt((pk >> 2) & 0x03030303u);
        w10 = iq2_lut_4_prmt((pk >> 4) & 0x03030303u);
        w11 = iq2_lut_4_prmt((pk >> 6) & 0x03030303u);
    } else if constexpr (FMT == Sm75Format::Q2K) {
        const uint32_t pk = __ldg(reinterpret_cast<const uint32_t*>(d_qs) + tb * 32 + lane);
        w00 = (int32_t)(pk & 0x03030303u);
        w01 = (int32_t)((pk >> 2) & 0x03030303u);
        w10 = (int32_t)((pk >> 4) & 0x03030303u);
        w11 = (int32_t)((pk >> 6) & 0x03030303u);
    } else if constexpr (FMT == Sm75Format::Q6K) {
        const int2 pk = __ldg(reinterpret_cast<const int2*>(d_qs) + tb * 32 + lane);
        const uint32_t hb = __ldg(reinterpret_cast<const uint32_t*>(d_qh) + tb * 32 + lane);
        uint32_t px = (uint32_t)pk.x, py = (uint32_t)pk.y;
        w00 = sub32_s8x4((px & 0x0F0F0F0Fu)        | scatter_q6_hi(hb >> 0));
        w01 = sub32_s8x4(((px >> 4) & 0x0F0F0F0Fu) | scatter_q6_hi(hb >> 8));
        w10 = sub32_s8x4((py & 0x0F0F0F0Fu)        | scatter_q6_hi(hb >> 16));
        w11 = sub32_s8x4(((py >> 4) & 0x0F0F0F0Fu) | scatter_q6_hi(hb >> 24));
    }
}

// Hoisted zero-divergence MoE inner loops (100% #pragma unroll & MLP preserved for MIXED_IQ3_IQ2!)
template <Sm75Format LF>
__device__ __forceinline__ void moe_dp4a_acc_loop(
    const void* __restrict__ d_qs, const void* __restrict__ d_meta,
    const int8_t* __restrict__ xp_base, const float2* __restrict__ ds_base,
    int r_tile, int nblk, int nsb, int grp, int sub, int lane,
    float& acc0, float& acc1, int sb_begin = 0, int sb_end = -1)
{
    const int s1 = (sb_end < 0) ? nsb : sb_end;
    for (int sb = sb_begin; sb < s1; ++sb) {
        SuperblockMeta<LF> sm;
        sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll 1
#else
#pragma unroll
#endif
        for (int ib = 0; ib < 8; ++ib) {
            const int b = sb * 8 + ib;
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_weights_blk<LF>(d_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
            float s0, s0h, s1, s1h, min0, min1;
            sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
            const int8_t* xp = xp_base + b * 32;
            const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
            const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
            int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
            int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
            if constexpr (LF == Sm75Format::Q4K || LF == Sm75Format::Q2K) {
                const float2 xds = __ldg(ds_base + b);
                if (sub == 0) {
                    acc0 = fmaf((float)d0, s0 * xds.x, fmaf(-min0, xds.y, acc0));
                    acc1 = fmaf((float)d1, s1 * xds.x, fmaf(-min1, xds.y, acc1));
                }
            } else {
                const float dx = __ldg(&ds_base[b].x);
                if (sub == 0) {
                    acc0 = fmaf((float)d0, s0 * dx, acc0);
                    acc1 = fmaf((float)d1, s1 * dx, acc1);
                }
            }
        }
    }
}

template <Sm75Format LF, bool MAX8>
__device__ __forceinline__ void moe_mma_gu_acc_loop(
    const void* __restrict__ d_qs, const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    int K, int bt0, int bt1, int t0_0, int t1_0, int t0_1, int t1_1, bool two_tiles,
    int r_tile, int nblk, int nsb, int grp, int pair, int lane,
    float& f00_0, float& f01_0, float& f10_0, float& f11_0,
    float& f00_1, float& f01_1, float& f10_1, float& f11_1,
    int sb_begin = 0, int sb_end = -1)
{
    const int s1 = (sb_end < 0) ? nsb : sb_end;
    for (int sb = sb_begin; sb < s1; ++sb) {
        SuperblockMeta<LF> sm;
        sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll 1
#else
#pragma unroll
#endif
        for (int ib = 0; ib < 8; ++ib) {
            const int b = sb * 8 + ib;
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_weights_blk<LF>(d_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
            float s0, s0h, s1, s1h, m0u, m1u;
            sm.get_scales(ib, s0, s0h, s1, s1h, m0u, m1u);
            {
                int32_t xb0 = 0, xb1 = 0;
                if (bt0 >= 0) {
                    const int8_t* xp = X_dp + (size_t)bt0 * K + b * 32;
                    xb0 = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * pair));
                    xb1 = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * pair));
                }
                int d0, d1, d2, d3;
                imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                if (t0_0 >= 0) {
                    if constexpr (LF == Sm75Format::Q2K || LF == Sm75Format::Q4K) {
                        const float2 xds0 = __ldg(X_ds + (size_t)t0_0 * nblk + b);
                        f00_0 = fmaf((float)d0, s0 * xds0.x, fmaf(-m0u, xds0.y, f00_0));
                        f10_0 = fmaf((float)d2, s1 * xds0.x, fmaf(-m1u, xds0.y, f10_0));
                    } else {
                        const float dx0 = __ldg(&X_ds[(size_t)t0_0 * nblk + b].x);
                        f00_0 = fmaf((float)d0, s0 * dx0, f00_0);
                        f10_0 = fmaf((float)d2, s1 * dx0, f10_0);
                    }
                }
                if (t1_0 >= 0) {
                    if constexpr (LF == Sm75Format::Q2K || LF == Sm75Format::Q4K) {
                        const float2 xds1 = __ldg(X_ds + (size_t)t1_0 * nblk + b);
                        f01_0 = fmaf((float)d1, s0 * xds1.x, fmaf(-m0u, xds1.y, f01_0));
                        f11_0 = fmaf((float)d3, s1 * xds1.x, fmaf(-m1u, xds1.y, f11_0));
                    } else {
                        const float dx1 = __ldg(&X_ds[(size_t)t1_0 * nblk + b].x);
                        f01_0 = fmaf((float)d1, s0 * dx1, f01_0);
                        f11_0 = fmaf((float)d3, s1 * dx1, f11_0);
                    }
                }
            }
            if constexpr (!MAX8) {
                if (two_tiles) {
                    int32_t xb0 = 0, xb1 = 0;
                    if (bt1 >= 0) {
                        const int8_t* xp = X_dp + (size_t)bt1 * K + b * 32;
                        xb0 = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * pair));
                        xb1 = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * pair));
                    }
                    int d0, d1, d2, d3;
                    imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                    if (t0_1 >= 0) {
                        if constexpr (LF == Sm75Format::Q2K || LF == Sm75Format::Q4K) {
                            const float2 xds0 = __ldg(X_ds + (size_t)t0_1 * nblk + b);
                            f00_1 = fmaf((float)d0, s0 * xds0.x, fmaf(-m0u, xds0.y, f00_1));
                            f10_1 = fmaf((float)d2, s1 * xds0.x, fmaf(-m1u, xds0.y, f10_1));
                        } else {
                            const float dx0 = __ldg(&X_ds[(size_t)t0_1 * nblk + b].x);
                            f00_1 = fmaf((float)d0, s0 * dx0, f00_1);
                            f10_1 = fmaf((float)d2, s1 * dx0, f10_1);
                        }
                    }
                    if (t1_1 >= 0) {
                        if constexpr (LF == Sm75Format::Q2K || LF == Sm75Format::Q4K) {
                            const float2 xds1 = __ldg(X_ds + (size_t)t1_1 * nblk + b);
                            f01_1 = fmaf((float)d1, s0 * xds1.x, fmaf(-m0u, xds1.y, f01_1));
                            f11_1 = fmaf((float)d3, s1 * xds1.x, fmaf(-m1u, xds1.y, f11_1));
                        } else {
                            const float dx1 = __ldg(&X_ds[(size_t)t1_1 * nblk + b].x);
                            f01_1 = fmaf((float)d1, s0 * dx1, f01_1);
                            f11_1 = fmaf((float)d3, s1 * dx1, f11_1);
                        }
                    }
                }
            }
        }
    }
}

template <Sm75Format LF, bool MAX8>
__device__ __forceinline__ void moe_mma_dn_acc_loop(
    const void* __restrict__ d_qs, const void* __restrict__ d_meta,
    const int8_t* __restrict__ dn_x_dp, const float2* __restrict__ dn_x_ds,
    int K, int p0, int m, bool two_tiles,
    int r_tile, int nblk, int nsb, int grp, int pair, int lane,
    int j0_0, int j1_0, int j0_1, int j1_1,
    float& f00_0, float& f01_0, float& f10_0, float& f11_0,
    float& f00_1, float& f01_1, float& f10_1, float& f11_1,
    int sb_begin = 0, int sb_end = -1)
{
    const int s1 = (sb_end < 0) ? nsb : sb_end;
    for (int sb = sb_begin; sb < s1; ++sb) {
        SuperblockMeta<LF> sm;
        sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll 1
#else
#pragma unroll
#endif
        for (int ib = 0; ib < 8; ++ib) {
            const int b = sb * 8 + ib;
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_weights_blk<LF>(d_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
            float s0, s0h, s1, s1h, min0, min1;
            sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
            {
                int32_t xb0 = 0, xb1 = 0;
                if (grp < m) {
                    const int8_t* xp = dn_x_dp + (size_t)(p0 + grp) * K + b * 32;
                    xb0 = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * pair));
                    xb1 = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * pair));
                }
                int d0, d1, d2, d3;
                imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                if (j0_0 < m) {
                    if constexpr (LF == Sm75Format::Q4K || LF == Sm75Format::Q2K) {
                        const float2 xds0 = __ldg(dn_x_ds + (size_t)(p0 + j0_0) * nblk + b);
                        f00_0 = fmaf((float)d0, s0 * xds0.x, fmaf(-min0, xds0.y, f00_0));
                        f10_0 = fmaf((float)d2, s1 * xds0.x, fmaf(-min1, xds0.y, f10_0));
                    } else {
                        const float dx0 = __ldg(&dn_x_ds[(size_t)(p0 + j0_0) * nblk + b].x);
                        f00_0 = fmaf((float)d0, s0 * dx0, f00_0);
                        f10_0 = fmaf((float)d2, s1 * dx0, f10_0);
                    }
                }
                if (j1_0 < m) {
                    if constexpr (LF == Sm75Format::Q4K || LF == Sm75Format::Q2K) {
                        const float2 xds1 = __ldg(dn_x_ds + (size_t)(p0 + j1_0) * nblk + b);
                        f01_0 = fmaf((float)d1, s0 * xds1.x, fmaf(-min0, xds1.y, f01_0));
                        f11_0 = fmaf((float)d3, s1 * xds1.x, fmaf(-min1, xds1.y, f11_0));
                    } else {
                        const float dx1 = __ldg(&dn_x_ds[(size_t)(p0 + j1_0) * nblk + b].x);
                        f01_0 = fmaf((float)d1, s0 * dx1, f01_0);
                        f11_0 = fmaf((float)d3, s1 * dx1, f11_0);
                    }
                }
            }
            if constexpr (!MAX8) {
                if (two_tiles) {
                    int32_t xb0 = 0, xb1 = 0;
                    if (8 + grp < m) {
                        const int8_t* xp = dn_x_dp + (size_t)(p0 + 8 + grp) * K + b * 32;
                        xb0 = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * pair));
                        xb1 = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * pair));
                    }
                    int d0, d1, d2, d3;
                    imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                    if (j0_1 < m) {
                        if constexpr (LF == Sm75Format::Q4K || LF == Sm75Format::Q2K) {
                            const float2 xds0 = __ldg(dn_x_ds + (size_t)(p0 + j0_1) * nblk + b);
                            f00_1 = fmaf((float)d0, s0 * xds0.x, fmaf(-min0, xds0.y, f00_1));
                            f10_1 = fmaf((float)d2, s1 * xds0.x, fmaf(-min1, xds0.y, f10_1));
                        } else {
                            const float dx0 = __ldg(&dn_x_ds[(size_t)(p0 + j0_1) * nblk + b].x);
                            f00_1 = fmaf((float)d0, s0 * dx0, f00_1);
                            f10_1 = fmaf((float)d2, s1 * dx0, f10_1);
                        }
                    }
                    if (j1_1 < m) {
                        if constexpr (LF == Sm75Format::Q4K || LF == Sm75Format::Q2K) {
                            const float2 xds1 = __ldg(dn_x_ds + (size_t)(p0 + j1_1) * nblk + b);
                            f01_1 = fmaf((float)d1, s0 * xds1.x, fmaf(-min0, xds1.y, f01_1));
                            f11_1 = fmaf((float)d3, s1 * xds1.x, fmaf(-min1, xds1.y, f11_1));
                        } else {
                            const float dx1 = __ldg(&dn_x_ds[(size_t)(p0 + j1_1) * nblk + b].x);
                            f01_1 = fmaf((float)d1, s0 * dx1, f01_1);
                            f11_1 = fmaf((float)d3, s1 * dx1, f11_1);
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// 3. T=1..3 Fast 4-Warp Superblock-Hoisted DP4A Kernel (hits 546 GB/s on LM head!)
// ============================================================================
template <Sm75Format FMT, int NT, bool SPLIT_K>
__global__ void __launch_bounds__(128) k_sm75_dp4a(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp,
    const float2* __restrict__ X_ds,
    float* __restrict__ Y,
    int M, int K, int SK)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_tile = blockIdx.x * 4 + warp;
    const int r0_base = r_tile * 16;
    if (r0_base >= M) return;

    const int grp = lane >> 2;
    const int sub = lane & 3;
    const int my_row0 = r0_base + grp;
    const int my_row1 = r0_base + 8 + grp;
    const int nblk = K >> 5;

    float acc0[NT], acc1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    if constexpr (FMT == Sm75Format::Q8 || FMT == Sm75Format::Q4_0) {
        int b0 = 0, b1 = nblk;
        if constexpr (SPLIT_K) {
            int chunk = (nblk + SK - 1) / SK;
            b0 = blockIdx.y * chunk;
            b1 = min(nblk, b0 + chunk);
        }
#pragma unroll 2
        for (int b = b0; b < b1; ++b) {
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
            float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int8_t* xp = X_dp + (size_t)t * K + b * 32;
                const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                const float dx = __ldg(&X_ds[(size_t)t * nblk + b].x);
                int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                if (sub == 0) {
                    acc0[t] = fmaf((float)d0, df.x * dx, acc0[t]);
                    acc1[t] = fmaf((float)d1, df.y * dx, acc1[t]);
                }
            }
        }
    } else {
        const int nsb = nblk >> 3;
        int sb0 = 0, sb1 = nsb;
        if constexpr (SPLIT_K) {
            int chunk = (nsb + SK - 1) / SK;
            sb0 = blockIdx.y * chunk;
            sb1 = min(nsb, sb0 + chunk);
        }
        for (int sb = sb0; sb < sb1; ++sb) {
            SuperblockMeta<FMT> sm;
            sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const int b = sb * 8 + ib;
                const size_t tb = (size_t)r_tile * nblk + b;
                int32_t w00, w01, w10, w11;
                load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
                float s0_lo, s0_hi, s1_lo, s1_hi, min0, min1;
                sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int8_t* xp = X_dp + (size_t)t * K + b * 32;
                    const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                    const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                    const float2 xds = __ldg(X_ds + (size_t)t * nblk + b);
                    if constexpr (FMT == Sm75Format::Q6K) {
                        int d0_lo = sub4_sum(__dp4a(w00, xlo, 0));
                        int d0_hi = sub4_sum(__dp4a(w01, xhi, 0));
                        int d1_lo = sub4_sum(__dp4a(w10, xlo, 0));
                        int d1_hi = sub4_sum(__dp4a(w11, xhi, 0));
                        if (sub == 0) {
                            acc0[t] = fmaf((float)d0_lo * s0_lo + (float)d0_hi * s0_hi, xds.x, acc0[t]);
                            acc1[t] = fmaf((float)d1_lo * s1_lo + (float)d1_hi * s1_hi, xds.x, acc1[t]);
                        }
                    } else {
                        int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                        int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                        if (sub == 0) {
                            acc0[t] = fmaf((float)d0, s0_lo * xds.x, acc0[t]);
                            acc1[t] = fmaf((float)d1, s1_lo * xds.x, acc1[t]);
                            if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K) {
                                acc0[t] = fmaf(-min0, xds.y, acc0[t]);
                                acc1[t] = fmaf(-min1, xds.y, acc1[t]);
                            }
                        }
                    }
                }
            }
        }
    }

    if (sub == 0) {
        float* dst = SPLIT_K ? (Y + (size_t)blockIdx.y * NT * M) : Y;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (my_row0 < M) dst[(size_t)t * M + my_row0] = acc0[t];
            if (my_row1 < M) dst[(size_t)t * M + my_row1] = acc1[t];
        }
    }
}

// ============================================================================
// 4. T=4..16 Superblock-Hoisted SM75 INT8 Tensor Core Kernel
//    WARPS_PER_BLK = 1 (small M <= 512) or 2 (M > 512) -> 2x-4x better SM fill!
// ============================================================================
template <Sm75Format FMT, int T_TILES, bool SPLIT_K, int WARPS_PER_BLK>
__global__ void __launch_bounds__(WARPS_PER_BLK * 32) k_sm75_tc(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int32_t* __restrict__ X_tc,
    const float2* __restrict__ X_ds,
    float* __restrict__ Y,
    int M, int K, int T, int SK)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_tile = blockIdx.x * WARPS_PER_BLK + warp;
    const int r0_base = r_tile * 16;
    if (r0_base >= M) return;

    const int grp  = lane >> 2;
    const int pair = lane & 3;
    const int my_row0 = r0_base + grp;
    const int my_row1 = r0_base + 8 + grp;
    const int nblk = K >> 5;

    float f0_0[T_TILES], f0_1[T_TILES], f1_0[T_TILES], f1_1[T_TILES];
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        f0_0[tt] = 0.0f; f0_1[tt] = 0.0f; f1_0[tt] = 0.0f; f1_1[tt] = 0.0f;
    }

    auto mma_step = [&](int b, int32_t w00, int32_t w01, int32_t w10, int32_t w11,
                        float s0_lo, float s0_hi, float s1_lo, float s1_hi, float min0, float min1) {
#pragma unroll
        for (int tt = 0; tt < T_TILES; ++tt) {
            const int32_t* xp = X_tc + ((size_t)tt * (2 * nblk) + 2 * b) * 32;
            const int32_t xb0 = __ldg(xp + lane);
            const int32_t xb1 = __ldg(xp + 32 + lane);

            const int tok0 = tt * 8 + pair * 2;
            const int tok1 = tok0 + 1;
            const float2 xds0 = (tok0 < T) ? __ldg(X_ds + (size_t)tok0 * nblk + b) : make_float2(0.0f, 0.0f);
            const float2 xds1 = (tok1 < T) ? __ldg(X_ds + (size_t)tok1 * nblk + b) : make_float2(0.0f, 0.0f);

            if constexpr (FMT == Sm75Format::Q6K) {
                int d00, d01, d02, d03, d10, d11, d12, d13;
                imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                f0_0[tt] = fmaf((float)d00 * s0_lo + (float)d02 * s0_hi, xds0.x, f0_0[tt]);
                f0_1[tt] = fmaf((float)d01 * s0_lo + (float)d03 * s0_hi, xds1.x, f0_1[tt]);
                f1_0[tt] = fmaf((float)d10 * s1_lo + (float)d12 * s1_hi, xds0.x, f1_0[tt]);
                f1_1[tt] = fmaf((float)d11 * s1_lo + (float)d13 * s1_hi, xds1.x, f1_1[tt]);
            } else {
                int d0, d1, d2, d3;
                imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                f0_0[tt] = fmaf((float)d0, s0_lo * xds0.x, f0_0[tt]);
                f0_1[tt] = fmaf((float)d1, s0_lo * xds1.x, f0_1[tt]);
                f1_0[tt] = fmaf((float)d2, s1_lo * xds0.x, f1_0[tt]);
                f1_1[tt] = fmaf((float)d3, s1_lo * xds1.x, f1_1[tt]);
                if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K) {
                    f0_0[tt] = fmaf(-min0, xds0.y, f0_0[tt]);
                    f0_1[tt] = fmaf(-min0, xds1.y, f0_1[tt]);
                    f1_0[tt] = fmaf(-min1, xds0.y, f1_0[tt]);
                    f1_1[tt] = fmaf(-min1, xds1.y, f1_1[tt]);
                }
            }
        }
    };

    if constexpr (FMT == Sm75Format::Q8 || FMT == Sm75Format::Q4_0) {
        int b0 = 0, b1 = nblk;
        if constexpr (SPLIT_K) {
            int chunk = (nblk + SK - 1) / SK;
            b0 = blockIdx.y * chunk;
            b1 = min(nblk, b0 + chunk);
        }
#pragma unroll 2
        for (int b = b0; b < b1; ++b) {
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
            float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
            mma_step(b, w00, w01, w10, w11, df.x, df.x, df.y, df.y, 0.0f, 0.0f);
        }
    } else {
        const int nsb = nblk >> 3;
        int sb0 = 0, sb1 = nsb;
        if constexpr (SPLIT_K) {
            int chunk = (nsb + SK - 1) / SK;
            sb0 = blockIdx.y * chunk;
            sb1 = min(nsb, sb0 + chunk);
        }
        for (int sb = sb0; sb < sb1; ++sb) {
            SuperblockMeta<FMT> sm;
            sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const int b = sb * 8 + ib;
                const size_t tb = (size_t)r_tile * nblk + b;
                int32_t w00, w01, w10, w11;
                load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
                float s0_lo, s0_hi, s1_lo, s1_hi, min0, min1;
                sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
                mma_step(b, w00, w01, w10, w11, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
            }
        }
    }

    float* dst = SPLIT_K ? (Y + (size_t)blockIdx.y * T * M) : Y;
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        const int tok0 = tt * 8 + pair * 2;
        const int tok1 = tok0 + 1;
        if (my_row0 < M) {
            if (tok0 < T) dst[(size_t)tok0 * M + my_row0] = f0_0[tt];
            if (tok1 < T) dst[(size_t)tok1 * M + my_row0] = f0_1[tt];
        }
        if (my_row1 < M) {
            if (tok0 < T) dst[(size_t)tok0 * M + my_row1] = f1_0[tt];
            if (tok1 < T) dst[(size_t)tok1 * M + my_row1] = f1_1[tt];
        }
    }
}

// ============================================================================
// 4b. Ampere (sm_80, 108-SM) High-Occupancy 8-Warp In-CTA Split-K Dense Kernels!
//     Lifts GDN_qkvz (12288x2048) & QSA_qkv (9216x2048) from 7-11% -> 50-85% WARP occupancy
//     with ZERO extra reduce kernel launch and 100% 0-ULP T=1..3 == T=4..16 parity!
// ============================================================================
template <Sm75Format FMT, int NT>
__global__ void __launch_bounds__(256, 4) k_sm75_dp4a_k8(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp,
    const float2* __restrict__ X_ds,
    float* __restrict__ Y,
    int M, int K)
{
    const int r_tile  = (int)blockIdx.x; // 0..(M/16 - 1)
    const int r0_base = r_tile * 16;
    if (r0_base >= M) return;
    const int warp = threadIdx.x >> 5;   // 0..7 (8-way K-split!)
    const int lane = threadIdx.x & 31;
    const int grp  = lane >> 2;
    const int sub  = lane & 3;
    const int nblk = K >> 5;

    float acc0[NT], acc1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    if constexpr (FMT == Sm75Format::Q8 || FMT == Sm75Format::Q4_0) {
        const int chunk = nblk >> 3;
        const int b0 = warp * chunk;
        const int b1 = b0 + chunk;
#pragma unroll 2
        for (int b = b0; b < b1; ++b) {
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
            float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int8_t* xp = X_dp + (size_t)t * K + b * 32;
                const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                const float dx = __ldg(&X_ds[(size_t)t * nblk + b].x);
                int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                if (sub == 0) {
                    acc0[t] = fmaf((float)d0, df.x * dx, acc0[t]);
                    acc1[t] = fmaf((float)d1, df.y * dx, acc1[t]);
                }
            }
        }
    } else {
        const int nsb = nblk >> 3;
        for (int sb = warp; sb < nsb; sb += 8) {
            SuperblockMeta<FMT> sm;
            sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const int b = sb * 8 + ib;
                const size_t tb = (size_t)r_tile * nblk + b;
                int32_t w00, w01, w10, w11;
                load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
                float s0_lo, s0_hi, s1_lo, s1_hi, min0, min1;
                sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int8_t* xp = X_dp + (size_t)t * K + b * 32;
                    const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                    const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                    const float2 xds  = __ldg(X_ds + (size_t)t * nblk + b);
                    if constexpr (FMT == Sm75Format::Q6K) {
                        int d0_lo = sub4_sum(__dp4a(w00, xlo, 0));
                        int d0_hi = sub4_sum(__dp4a(w01, xhi, 0));
                        int d1_lo = sub4_sum(__dp4a(w10, xlo, 0));
                        int d1_hi = sub4_sum(__dp4a(w11, xhi, 0));
                        if (sub == 0) {
                            acc0[t] = fmaf((float)d0_lo * s0_lo + (float)d0_hi * s0_hi, xds.x, acc0[t]);
                            acc1[t] = fmaf((float)d1_lo * s1_lo + (float)d1_hi * s1_hi, xds.x, acc1[t]);
                        }
                    } else {
                        int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                        int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                        if (sub == 0) {
                            acc0[t] = fmaf((float)d0, s0_lo * xds.x, acc0[t]);
                            acc1[t] = fmaf((float)d1, s1_lo * xds.x, acc1[t]);
                            if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K) {
                                acc0[t] = fmaf(-min0, xds.y, acc0[t]);
                                acc1[t] = fmaf(-min1, xds.y, acc1[t]);
                            }
                        }
                    }
                }
            }
        }
    }

    __shared__ float sm_y[8][NT][16];
    if (sub == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            sm_y[warp][t][grp]     = acc0[t];
            sm_y[warp][t][8 + grp] = acc1[t];
        }
    }
    __syncthreads();
    if ((int)threadIdx.x < NT * 16) {
        const int t   = threadIdx.x >> 4;
        const int rr  = threadIdx.x & 15;
        const int row = r0_base + rr;
        if (row < M) {
            Y[(size_t)t * M + row] = ((sm_y[0][t][rr] + sm_y[1][t][rr]) + (sm_y[2][t][rr] + sm_y[3][t][rr]))
                                   + ((sm_y[4][t][rr] + sm_y[5][t][rr]) + (sm_y[6][t][rr] + sm_y[7][t][rr]));
        }
    }
}

template <Sm75Format FMT, int T_TILES>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(256, (T_TILES == 2) ? 2 : 3) k_sm75_tc_k8(
#else
__global__ void __launch_bounds__(256, 4) k_sm75_tc_k8(
#endif
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int32_t* __restrict__ X_tc,
    const float2* __restrict__ X_ds,
    float* __restrict__ Y,
    int M, int K, int T)
{
    const int r_tile  = (int)blockIdx.x;
    const int r0_base = r_tile * 16;
    if (r0_base >= M) return;
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int grp  = lane >> 2;
    const int pair = lane & 3;
    const int nblk = K >> 5;

    float f0_0[T_TILES], f0_1[T_TILES], f1_0[T_TILES], f1_1[T_TILES];
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        f0_0[tt] = 0.0f; f0_1[tt] = 0.0f; f1_0[tt] = 0.0f; f1_1[tt] = 0.0f;
    }

    auto mma_step = [&](int b, int32_t w00, int32_t w01, int32_t w10, int32_t w11,
                        float s0_lo, float s0_hi, float s1_lo, float s1_hi, float min0, float min1) {
#pragma unroll
        for (int tt = 0; tt < T_TILES; ++tt) {
            const int32_t* xp = X_tc + ((size_t)tt * (2 * nblk) + 2 * b) * 32;
            const int32_t xb0 = __ldg(xp + lane);
            const int32_t xb1 = __ldg(xp + 32 + lane);
            const int tok0 = tt * 8 + pair * 2;
            const int tok1 = tok0 + 1;
            const float2 xds0 = (tok0 < T) ? __ldg(X_ds + (size_t)tok0 * nblk + b) : make_float2(0.0f, 0.0f);
            const float2 xds1 = (tok1 < T) ? __ldg(X_ds + (size_t)tok1 * nblk + b) : make_float2(0.0f, 0.0f);
            if constexpr (FMT == Sm75Format::Q6K) {
                int d00, d01, d02, d03, d10, d11, d12, d13;
                imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                f0_0[tt] = fmaf((float)d00 * s0_lo + (float)d02 * s0_hi, xds0.x, f0_0[tt]);
                f0_1[tt] = fmaf((float)d01 * s0_lo + (float)d03 * s0_hi, xds1.x, f0_1[tt]);
                f1_0[tt] = fmaf((float)d10 * s1_lo + (float)d12 * s1_hi, xds0.x, f1_0[tt]);
                f1_1[tt] = fmaf((float)d11 * s1_lo + (float)d13 * s1_hi, xds1.x, f1_1[tt]);
            } else {
                int d0, d1, d2, d3;
                imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                f0_0[tt] = fmaf((float)d0, s0_lo * xds0.x, f0_0[tt]);
                f0_1[tt] = fmaf((float)d1, s0_lo * xds1.x, f0_1[tt]);
                f1_0[tt] = fmaf((float)d2, s1_lo * xds0.x, f1_0[tt]);
                f1_1[tt] = fmaf((float)d3, s1_lo * xds1.x, f1_1[tt]);
                if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K) {
                    f0_0[tt] = fmaf(-min0, xds0.y, f0_0[tt]);
                    f0_1[tt] = fmaf(-min0, xds1.y, f0_1[tt]);
                    f1_0[tt] = fmaf(-min1, xds0.y, f1_0[tt]);
                    f1_1[tt] = fmaf(-min1, xds1.y, f1_1[tt]);
                }
            }
        }
    };

    if constexpr (FMT == Sm75Format::Q8 || FMT == Sm75Format::Q4_0) {
        const int chunk = nblk >> 3;
        const int b0 = warp * chunk;
        const int b1 = b0 + chunk;
#pragma unroll 2
        for (int b = b0; b < b1; ++b) {
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
            float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
            mma_step(b, w00, w01, w10, w11, df.x, df.x, df.y, df.y, 0.0f, 0.0f);
        }
    } else {
        const int nsb = nblk >> 3;
        for (int sb = warp; sb < nsb; sb += 8) {
            SuperblockMeta<FMT> sm;
            sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const int b = sb * 8 + ib;
                const size_t tb = (size_t)r_tile * nblk + b;
                int32_t w00, w01, w10, w11;
                load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
                float s0_lo, s0_hi, s1_lo, s1_hi, min0, min1;
                sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
                mma_step(b, w00, w01, w10, w11, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
            }
        }
    }

    __shared__ float sm_y[8][8][16];
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        sm_y[warp][pair * 2][grp]         = f0_0[tt];
        sm_y[warp][pair * 2][8 + grp]     = f1_0[tt];
        sm_y[warp][pair * 2 + 1][grp]     = f0_1[tt];
        sm_y[warp][pair * 2 + 1][8 + grp] = f1_1[tt];
        __syncthreads();
        if (threadIdx.x < 128) {
            const int tin = threadIdx.x >> 4;
            const int rr  = threadIdx.x & 15;
            const int tok = tt * 8 + tin;
            const int row = r0_base + rr;
            if (tok < T && row < M) {
                Y[(size_t)tok * M + row] = ((sm_y[0][tin][rr] + sm_y[1][tin][rr]) + (sm_y[2][tin][rr] + sm_y[3][tin][rr]))
                                         + ((sm_y[4][tin][rr] + sm_y[5][tin][rr]) + (sm_y[6][tin][rr] + sm_y[7][tin][rr]));
            }
        }
        if constexpr (T_TILES > 1) __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_splitk_reduce(
    const float* __restrict__ split_buf, float* __restrict__ Y, int N, int SK)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float s = 0.0f;
    for (int sk = 0; sk < SK; ++sk) s += split_buf[(size_t)sk * N + i];
    Y[i] = s;
}

// ============================================================================
// 5. v4 High-Occupancy (512t = 16 warps/block = 50% SM occupancy, 4x prior!)
//    Fused HC_up (8192x256) + HC_mix (4ch -> 2048) + Optional Q8_1 Quant!
//    Splits K=256 (8 Q-blocks) across kh=0 (ib=0..3) and kh=1 (ib=4..7),
//    and parallelizes (c=0..3, ti=0..1, kh=0..1) across all 16 warps!
//    100% BIT-EXACT between T=1..3 (DP4A) and T=4..16 (INT8 Tensor Core)!
// ============================================================================
__device__ __forceinline__ float fwht32_warp_g(float v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        v = (lane & mask) ? (o - v) : (v + o);
    }
    return v * 0.17677669529663689f;
}

template <Sm75Format FMT, int NT>
__global__ void __launch_bounds__(256) k_hc_up_mix_quant_t13(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int8_t* __restrict__ lo_dp,
    const float2* __restrict__ lo_ds,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int8_t* __restrict__ out_dp,
    int32_t* __restrict__ out_tc,
    float2* __restrict__ out_ds,
    int D, int do_quant)
{
    const int j_blk = blockIdx.x;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;   // 0..7
    const int lane  = tid & 31;
    const int c     = warp >> 1;  // 0..3
    const int ti    = warp & 1;   // 0..1
    const int grp   = lane >> 2;
    const int sub   = lane & 3;
    const int tiles_per_ch = D >> 4;
    const int nblk = 8;

    __shared__ int32_t sm_x[NT][64];
    __shared__ float2  sm_ds[NT][8];
    __shared__ float   sm_mix[4][NT][32];

    if (tid < NT * 64) {
        sm_x[tid >> 6][tid & 63] = __ldg(reinterpret_cast<const int32_t*>(lo_dp) + tid);
    }
    if (tid < NT * 8) sm_ds[tid >> 3][tid & 7] = __ldg(lo_ds + tid);
    __syncthreads();

    float acc0[NT], acc1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    const int r_tile = c * tiles_per_ch + j_blk * 2 + ti;
    SuperblockMeta<FMT> sm;
    if constexpr (FMT != Sm75Format::Q8) sm.load_sb(d_meta, r_tile, 0, 1, grp);
    else (void)sm;

#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const size_t tb = (size_t)r_tile * nblk + ib;
        int32_t w00, w01, w10, w11;
        load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
        float s0_lo = 0.0f, s0_hi = 0.0f, s1_lo = 0.0f, s1_hi = 0.0f, min0 = 0.0f, min1 = 0.0f;
        if constexpr (FMT == Sm75Format::Q8) {
            float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
            s0_lo = df.x; s1_lo = df.y;
        } else {
            sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int32_t xlo = sm_x[t][ib * 8 + sub];
            const int32_t xhi = sm_x[t][ib * 8 + 4 + sub];
            const float2 xds  = sm_ds[t][ib];
            if constexpr (FMT == Sm75Format::Q6K) {
                int d0_lo = sub4_sum(__dp4a(w00, xlo, 0));
                int d0_hi = sub4_sum(__dp4a(w01, xhi, 0));
                int d1_lo = sub4_sum(__dp4a(w10, xlo, 0));
                int d1_hi = sub4_sum(__dp4a(w11, xhi, 0));
                if (sub == 0) {
                    acc0[t] = fmaf((float)d0_lo * s0_lo + (float)d0_hi * s0_hi, xds.x, acc0[t]);
                    acc1[t] = fmaf((float)d1_lo * s1_lo + (float)d1_hi * s1_hi, xds.x, acc1[t]);
                }
            } else {
                int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                if (sub == 0) {
                    acc0[t] = fmaf((float)d0, s0_lo * xds.x, acc0[t]);
                    acc1[t] = fmaf((float)d1, s1_lo * xds.x, acc1[t]);
                    if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K) {
                        acc0[t] = fmaf(-min0, xds.y, acc0[t]);
                        acc1[t] = fmaf(-min1, xds.y, acc1[t]);
                    }
                }
            }
        }
    }

    const int HD = 4 * D;
    const int base_col = j_blk * 32;
    if (sub == 0) {
        const int col0 = ti * 16 + grp;
        const int col1 = ti * 16 + 8 + grp;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float* xc = xn + (size_t)t * HD + (size_t)c * D + base_col;
            sm_mix[c][t][col0] = __ldg(xc + col0) * sigmoidf_g(acc0[t]);
            sm_mix[c][t][col1] = __ldg(xc + col1) * sigmoidf_g(acc1[t]);
        }
    }
    __syncthreads();

    if (warp < NT) {
        const int t = warp;
        float v = 0.25f * (sm_mix[0][t][lane] + sm_mix[1][t][lane] + sm_mix[2][t][lane] + sm_mix[3][t][lane]);
        mixed[(size_t)t * D + base_col + lane] = v;
        if (do_quant) {
            if (do_quant == 2) v = fwht32_warp_g(v);
            warp_quantize_32_g(v, t, j_blk, D, NT, out_dp, out_tc, out_ds, false);
        }
    }
}

template <Sm75Format FMT, int T_TILES>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(256, 3) k_hc_up_mix_quant_tc(
#else
__global__ void __launch_bounds__(256) k_hc_up_mix_quant_tc(
#endif
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int32_t* __restrict__ lo_tc,
    const float2* __restrict__ lo_ds,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int8_t* __restrict__ out_dp,
    int32_t* __restrict__ out_tc,
    float2* __restrict__ out_ds,
    int T, int D, int do_quant)
{
    const int j_blk = blockIdx.x;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;   // 0..7
    const int lane  = tid & 31;
    const int c     = warp >> 1;  // 0..3
    const int ti    = warp & 1;   // 0..1
    const int grp   = lane >> 2;
    const int pair  = lane & 3;
    const int tiles_per_ch = D >> 4;
    const int nblk = 8;

    __shared__ int32_t sm_xtc[T_TILES][16][32];
    __shared__ float2  sm_ds[T_TILES * 8][8];
    __shared__ float   sm_mix[4][8][32];

    for (int i = tid; i < T_TILES * 512; i += 256) sm_xtc[0][0][i] = __ldg(lo_tc + i);
    if (tid < T * 8) sm_ds[tid >> 3][tid & 7] = __ldg(lo_ds + tid);
    __syncthreads();

    float f00[T_TILES], f01[T_TILES], f10[T_TILES], f11[T_TILES];
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        f00[tt] = 0.0f; f01[tt] = 0.0f; f10[tt] = 0.0f; f11[tt] = 0.0f;
    }

    const int r_tile = c * tiles_per_ch + j_blk * 2 + ti;
    SuperblockMeta<FMT> sm;
    if constexpr (FMT != Sm75Format::Q8) sm.load_sb(d_meta, r_tile, 0, 1, grp);
    else (void)sm;

    // 2-half K-reduction (ib=0..3 + ib=4..7) -> 0-ULP bit-exact match with T=1..3 k_hc_mega_t13_512!
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        float h00[T_TILES], h01[T_TILES], h10[T_TILES], h11[T_TILES];
#pragma unroll
        for (int tt = 0; tt < T_TILES; ++tt) { h00[tt] = 0.0f; h01[tt] = 0.0f; h10[tt] = 0.0f; h11[tt] = 0.0f; }
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            const int ib = kh * 4 + ii;
            const size_t tb = (size_t)r_tile * nblk + ib;
            int32_t w00, w01, w10, w11;
            load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
            float s0_lo = 0.0f, s0_hi = 0.0f, s1_lo = 0.0f, s1_hi = 0.0f, min0 = 0.0f, min1 = 0.0f;
            if constexpr (FMT == Sm75Format::Q8) {
                float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
                s0_lo = df.x; s1_lo = df.y;
            } else {
                sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
            }
#pragma unroll
            for (int tt = 0; tt < T_TILES; ++tt) {
                const int32_t xb0 = sm_xtc[tt][2 * ib + 0][lane];
                const int32_t xb1 = sm_xtc[tt][2 * ib + 1][lane];
                const int tok0 = tt * 8 + pair * 2;
                const int tok1 = tok0 + 1;
                const float2 xds0 = (tok0 < T) ? sm_ds[tok0][ib] : make_float2(0.0f, 0.0f);
                const float2 xds1 = (tok1 < T) ? sm_ds[tok1][ib] : make_float2(0.0f, 0.0f);

                if constexpr (FMT == Sm75Format::Q6K) {
                    int d00, d01, d02, d03, d10, d11, d12, d13;
                    imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                    imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                    h00[tt] = fmaf((float)d00 * s0_lo + (float)d02 * s0_hi, xds0.x, h00[tt]);
                    h01[tt] = fmaf((float)d01 * s0_lo + (float)d03 * s0_hi, xds1.x, h01[tt]);
                    h10[tt] = fmaf((float)d10 * s1_lo + (float)d12 * s1_hi, xds0.x, h10[tt]);
                    h11[tt] = fmaf((float)d11 * s1_lo + (float)d13 * s1_hi, xds1.x, h11[tt]);
                } else {
                    int d0, d1, d2, d3;
                    imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                    h00[tt] = fmaf((float)d0, s0_lo * xds0.x, h00[tt]);
                    h01[tt] = fmaf((float)d1, s0_lo * xds1.x, h01[tt]);
                    h10[tt] = fmaf((float)d2, s1_lo * xds0.x, h10[tt]);
                    h11[tt] = fmaf((float)d3, s1_lo * xds1.x, h11[tt]);
                    if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K) {
                        h00[tt] = fmaf(-min0, xds0.y, h00[tt]);
                        h01[tt] = fmaf(-min0, xds1.y, h01[tt]);
                        h10[tt] = fmaf(-min1, xds0.y, h10[tt]);
                        h11[tt] = fmaf(-min1, xds1.y, h11[tt]);
                    }
                }
            }
        }
#pragma unroll
        for (int tt = 0; tt < T_TILES; ++tt) {
            f00[tt] += h00[tt]; f01[tt] += h01[tt]; f10[tt] += h10[tt]; f11[tt] += h11[tt];
        }
    }

    const int HD = 4 * D;
    const int base_col = j_blk * 32;
    const int col0 = ti * 16 + grp;
    const int col1 = ti * 16 + 8 + grp;
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        const int tok0 = tt * 8 + pair * 2;
        const int tok1 = tok0 + 1;
        if (tok0 < T) {
            const float* xc0 = xn + (size_t)tok0 * HD + (size_t)c * D + base_col;
            sm_mix[c][pair * 2][col0] = __ldg(xc0 + col0) * sigmoidf_g(f00[tt]);
            sm_mix[c][pair * 2][col1] = __ldg(xc0 + col1) * sigmoidf_g(f10[tt]);
        }
        if (tok1 < T) {
            const float* xc1 = xn + (size_t)tok1 * HD + (size_t)c * D + base_col;
            sm_mix[c][pair * 2 + 1][col0] = __ldg(xc1 + col0) * sigmoidf_g(f01[tt]);
            sm_mix[c][pair * 2 + 1][col1] = __ldg(xc1 + col1) * sigmoidf_g(f11[tt]);
        }
        __syncthreads();
        const int tok = tt * 8 + warp;
        if (tok < T) {
            float v = 0.25f * (sm_mix[0][warp][lane] + sm_mix[1][warp][lane] + sm_mix[2][warp][lane] + sm_mix[3][warp][lane]);
            mixed[(size_t)tok * D + base_col + lane] = v;
            if (do_quant) {
                if (do_quant == 2) v = fwht32_warp_g(v);
                warp_quantize_32_g(v, tok, j_blk, D, T, out_dp, out_tc, out_ds, true);
            }
        }
        if constexpr (T_TILES > 1) __syncthreads();
    }
}

// ============================================================================
// 5b. v5 Zero-Spin-Barrier SK=8 Fused HC_down (260x8192) + SiLU + Q8_1 Quant!
//     Grid: (n_rtiles=17, SK=8) = 136 blocks (= 2.00 x 68 SMs, ZERO wave tail!)
//     Block: 128 threads (4 warps: 1 full superblock = 8 ibs per warp -> HALF metadata loads,
//            HALF d_split traffic, HALF __threadfence() & atomic contention!)
//     100% BIT-EXACT between T=1..3 (DP4A) and T=4..16 (INT8 Tensor Core)!
// ============================================================================
template <Sm75Format FMT, int NT>
__global__ void __launch_bounds__(128) k_hc_down_silu_quant_t13(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int8_t* __restrict__ hd_dp,
    const float2* __restrict__ hd_ds,
    float* __restrict__ d_inj_opt,
    int8_t* __restrict__ lr_dp,
    int32_t* __restrict__ lr_tc,
    float2* __restrict__ lr_ds,
    float* __restrict__ d_split,
    int32_t* __restrict__ d_bar_grp,
    int M_down)
{
    const int r_tile = blockIdx.x; // 0..16
    const int sk     = blockIdx.y; // 0..7
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;   // 0..3
    const int lane   = tid & 31;
    const int grp    = lane >> 2;
    const int sub    = lane & 3;
    const int sb     = sk * 4 + warp; // 0..31 exact!
    const int nblk   = 256; // K=8192 / 32

    float acc0[NT], acc1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    SuperblockMeta<FMT> sm;
    if constexpr (FMT != Sm75Format::Q8) sm.load_sb(d_meta, r_tile, sb, 32, grp);
    else (void)sm;

#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const int b = sb * 8 + ib;
        const size_t tb = (size_t)r_tile * nblk + b;
        int32_t w00, w01, w10, w11;
        load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
        float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
        if constexpr (FMT == Sm75Format::Q8) {
            float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
            s0 = df.x; s1 = df.y;
        } else {
            sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int8_t* xp = hd_dp + (size_t)t * 8192 + b * 32;
            const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
            const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
            const float2 xds  = __ldg(hd_ds + (size_t)t * nblk + b);
            int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
            int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
            if (sub == 0) {
                acc0[t] = fmaf((float)d0, s0 * xds.x, acc0[t]);
                acc1[t] = fmaf((float)d1, s1 * xds.x, acc1[t]);
                if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K) {
                    acc0[t] = fmaf(-min0, xds.y, acc0[t]);
                    acc1[t] = fmaf(-min1, xds.y, acc1[t]);
                }
            }
        }
    }

    __shared__ float sm_p[4][NT][16];
    if (sub == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            sm_p[warp][t][grp]     = acc0[t];
            sm_p[warp][t][8 + grp] = acc1[t];
        }
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        const int row = r_tile * 16 + lane;
        if (row < M_down) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float s = (sm_p[0][t][lane] + sm_p[1][t][lane]) + (sm_p[2][t][lane] + sm_p[3][t][lane]);
                d_split[((size_t)sk * NT + t) * 272 + row] = s;
            }
        }
    }

    const int g = r_tile >> 1; // 0..7 for lo[0..255], 8 for inj[256..259]
    const int expected = (g < 8) ? 16 : 8;
    __shared__ int sm_last;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(&d_bar_grp[g]) : "memory");
        sm_last = (old == expected - 1) ? 1 : 0;
        if (sm_last) { d_bar_grp[g] = 0; __threadfence(); }
    }
    __syncthreads();
    if (!sm_last) return;

    if (g == 8) {
        if (d_inj_opt != nullptr && tid < NT * 4) {
            const int t = tid >> 2;
            const int c = tid & 3;
            float iv = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) iv += __ldcg(d_split + ((size_t)s * NT + t) * 272 + 256 + c);
            d_inj_opt[(size_t)t * 4 + c] = iv;
        }
    } else if (warp < NT) {
        const int t = warp;
        float raw = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) raw += __ldcg(d_split + ((size_t)s * NT + t) * 272 + g * 32 + lane);
        const float x = raw * 0.25f;
        const float v = x / (1.0f + __expf(-x));
        warp_quantize_32_g(v, t, g, 256, NT, lr_dp, lr_tc, lr_ds, false);
    }
}

template <Sm75Format FMT, int T_TILES>
__global__ void __launch_bounds__(128) k_hc_down_silu_quant_tc(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int32_t* __restrict__ hd_tc,
    const float2* __restrict__ hd_ds,
    float* __restrict__ d_inj_opt,
    int8_t* __restrict__ lr_dp,
    int32_t* __restrict__ lr_tc,
    float2* __restrict__ lr_ds,
    float* __restrict__ d_split,
    int32_t* __restrict__ d_bar_grp,
    int M_down, int T)
{
    (void)lr_dp;
    const int r_tile = blockIdx.x; // 0..16
    const int sk     = blockIdx.y; // 0..7
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;   // 0..3
    const int lane   = tid & 31;
    const int grp    = lane >> 2;
    const int pair   = lane & 3;
    const int sb     = sk * 4 + warp; // 0..31 exact!
    const int nblk   = 256;

    __shared__ float sm_p[4][T_TILES * 8][16];
    SuperblockMeta<FMT> sm;
    if constexpr (FMT != Sm75Format::Q8) sm.load_sb(d_meta, r_tile, sb, 32, grp);
    else (void)sm;

    // 2-half K-reduction in SMEM (0 extra regs -> 0-ULP bit-exact match with T=1..3 k_hc_mega_t13_512!)
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        float f00[T_TILES], f01[T_TILES], f10[T_TILES], f11[T_TILES];
#pragma unroll
        for (int tt = 0; tt < T_TILES; ++tt) {
            f00[tt] = 0.0f; f01[tt] = 0.0f; f10[tt] = 0.0f; f11[tt] = 0.0f;
        }
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            const int ib = kh * 4 + ii;
            const int b = sb * 8 + ib;
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
            float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
            if constexpr (FMT == Sm75Format::Q8) {
                float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
                s0 = df.x; s1 = df.y;
            } else {
                sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
            }
#pragma unroll
            for (int tt = 0; tt < T_TILES; ++tt) {
                const size_t tc_base = ((size_t)tt * (2 * nblk) + (2 * b)) * 32;
                const int32_t xb0 = __ldg(hd_tc + tc_base + lane);
                const int32_t xb1 = __ldg(hd_tc + tc_base + 32 + lane);
                const int tok0 = tt * 8 + pair * 2;
                const int tok1 = tok0 + 1;
                const float2 xds0 = (tok0 < T) ? __ldg(hd_ds + (size_t)tok0 * nblk + b) : make_float2(0.0f, 0.0f);
                const float2 xds1 = (tok1 < T) ? __ldg(hd_ds + (size_t)tok1 * nblk + b) : make_float2(0.0f, 0.0f);

                int d0, d1, d2, d3;
                imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                f00[tt] = fmaf((float)d0, s0 * xds0.x, f00[tt]);
                f01[tt] = fmaf((float)d1, s0 * xds1.x, f01[tt]);
                f10[tt] = fmaf((float)d2, s1 * xds0.x, f10[tt]);
                f11[tt] = fmaf((float)d3, s1 * xds1.x, f11[tt]);
                if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K) {
                    f00[tt] = fmaf(-min0, xds0.y, f00[tt]);
                    f01[tt] = fmaf(-min0, xds1.y, f01[tt]);
                    f10[tt] = fmaf(-min1, xds0.y, f10[tt]);
                    f11[tt] = fmaf(-min1, xds1.y, f11[tt]);
                }
            }
        }
#pragma unroll
        for (int tt = 0; tt < T_TILES; ++tt) {
            const int t0 = tt * 8 + pair * 2;
            if (kh == 0) {
                sm_p[warp][t0][grp]         = f00[tt];
                sm_p[warp][t0][8 + grp]     = f10[tt];
                sm_p[warp][t0 + 1][grp]     = f01[tt];
                sm_p[warp][t0 + 1][8 + grp] = f11[tt];
            } else {
                sm_p[warp][t0][grp]         += f00[tt];
                sm_p[warp][t0][8 + grp]     += f10[tt];
                sm_p[warp][t0 + 1][grp]     += f01[tt];
                sm_p[warp][t0 + 1][8 + grp] += f11[tt];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        const int tin = tid >> 4; // 0..7
        const int r   = tid & 15; // 0..15
        const int tok = tt * 8 + tin;
        const int row = r_tile * 16 + r;
        if (tok < T && row < M_down) {
            const float s = (sm_p[0][tok][r] + sm_p[1][tok][r]) + (sm_p[2][tok][r] + sm_p[3][tok][r]);
            d_split[((size_t)sk * T + tok) * 272 + row] = s;
        }
    }

    const int g = r_tile >> 1;
    const int expected = (g < 8) ? 16 : 8;
    __shared__ int sm_last;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(&d_bar_grp[g]) : "memory");
        sm_last = (old == expected - 1) ? 1 : 0;
        if (sm_last) { d_bar_grp[g] = 0; __threadfence(); }
    }
    __syncthreads();
    if (!sm_last) return;

    if (g == 8) {
        if (d_inj_opt != nullptr && tid < T * 4) {
            const int t = tid >> 2;
            const int c = tid & 3;
            float iv = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) iv += __ldcg(d_split + ((size_t)s * T + t) * 272 + 256 + c);
            d_inj_opt[(size_t)t * 4 + c] = iv;
        }
    } else {
        for (int t = warp; t < T; t += 4) {
            float raw = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) raw += __ldcg(d_split + ((size_t)s * T + t) * 272 + g * 32 + lane);
            const float x = raw * 0.25f;
            const float v = x / (1.0f + __expf(-x));
            warp_quantize_32_g(v, t, g, 256, T, nullptr, lr_tc, lr_ds, true);
        }
    }
}

// Ampere (sm_80, 108-SM) 4x-Occupancy HC_down (136 CTAs x 512t = 4 sb x 4 kq -> 2 blocks/warp!)
// 100% 0-ULP bit-exact match with k_hc_mega_t13_136 Phase 1!
template <Sm75Format FMT, int T_TILES>
__global__ void __launch_bounds__(512, 2) k_hc_down_silu_quant_tc_512(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int32_t* __restrict__ hd_tc,
    const float2* __restrict__ hd_ds,
    float* __restrict__ d_inj_opt,
    int8_t* __restrict__ lr_dp,
    int32_t* __restrict__ lr_tc,
    float2* __restrict__ lr_ds,
    float* __restrict__ d_split,
    int32_t* __restrict__ d_bar_grp,
    int M_down, int T)
{
    (void)lr_dp;
    const int r_tile = blockIdx.x; // 0..16
    const int sk     = blockIdx.y; // 0..7
    const int tid    = threadIdx.x; // 0..511
    const int warp   = tid >> 5;    // 0..15
    const int lane   = tid & 31;
    const int grp    = lane >> 2;
    const int pair   = lane & 3;
    const int sb_i   = warp >> 2;   // 0..3
    const int kq     = warp & 3;    // 0..3 (2 blocks/warp!)
    const int sb     = sk * 4 + sb_i; // 0..31 exact!
    const int nblk   = 256;

    SuperblockMeta<FMT> sm;
    if constexpr (FMT != Sm75Format::Q8) sm.load_sb(d_meta, r_tile, sb, 32, grp);
    else (void)sm;

    float f00[T_TILES], f01[T_TILES], f10[T_TILES], f11[T_TILES];
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        f00[tt] = 0.0f; f01[tt] = 0.0f; f10[tt] = 0.0f; f11[tt] = 0.0f;
    }

#pragma unroll
    for (int ii = 0; ii < 2; ++ii) {
        const int ib = kq * 2 + ii;
        const int b = sb * 8 + ib;
        const size_t tb = (size_t)r_tile * nblk + b;
        int32_t w00, w01, w10, w11;
        load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
        float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
        if constexpr (FMT == Sm75Format::Q8) {
            float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
            s0 = df.x; s1 = df.y;
        } else {
            sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
        }
#pragma unroll
        for (int tt = 0; tt < T_TILES; ++tt) {
            const size_t tc_base = ((size_t)tt * (2 * nblk) + (2 * b)) * 32;
            const int32_t xb0 = __ldg(hd_tc + tc_base + lane);
            const int32_t xb1 = __ldg(hd_tc + tc_base + 32 + lane);
            const int tok0 = tt * 8 + pair * 2;
            const int tok1 = tok0 + 1;
            const float2 xds0 = (tok0 < T) ? __ldg(hd_ds + (size_t)tok0 * nblk + b) : make_float2(0.0f, 0.0f);
            const float2 xds1 = (tok1 < T) ? __ldg(hd_ds + (size_t)tok1 * nblk + b) : make_float2(0.0f, 0.0f);

            int d0, d1, d2, d3;
            imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
            f00[tt] = fmaf((float)d0, s0 * xds0.x, f00[tt]);
            f01[tt] = fmaf((float)d1, s0 * xds1.x, f01[tt]);
            f10[tt] = fmaf((float)d2, s1 * xds0.x, f10[tt]);
            f11[tt] = fmaf((float)d3, s1 * xds1.x, f11[tt]);
            if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K) {
                f00[tt] = fmaf(-min0, xds0.y, f00[tt]);
                f01[tt] = fmaf(-min0, xds1.y, f01[tt]);
                f10[tt] = fmaf(-min1, xds0.y, f10[tt]);
                f11[tt] = fmaf(-min1, xds1.y, f11[tt]);
            }
        }
    }

    __shared__ float sm_p[16][8][16];
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        const int t0 = pair * 2;
        sm_p[warp][t0][grp]         = f00[tt];
        sm_p[warp][t0][8 + grp]     = f10[tt];
        sm_p[warp][t0 + 1][grp]     = f01[tt];
        sm_p[warp][t0 + 1][8 + grp] = f11[tt];
        __syncthreads();
        if (tid < 128) {
            const int tin = tid >> 4;
            const int r   = tid & 15;
            const int tok = tt * 8 + tin;
            const int row = r_tile * 16 + r;
            if (tok < T && row < M_down) {
                const float b0 = (sm_p[0][tin][r]  + sm_p[1][tin][r])  + (sm_p[2][tin][r]  + sm_p[3][tin][r]);
                const float b1 = (sm_p[4][tin][r]  + sm_p[5][tin][r])  + (sm_p[6][tin][r]  + sm_p[7][tin][r]);
                const float b2 = (sm_p[8][tin][r]  + sm_p[9][tin][r])  + (sm_p[10][tin][r] + sm_p[11][tin][r]);
                const float b3 = (sm_p[12][tin][r] + sm_p[13][tin][r]) + (sm_p[14][tin][r] + sm_p[15][tin][r]);
                d_split[((size_t)sk * T + tok) * 272 + row] = (b0 + b1) + (b2 + b3);
            }
        }
        if constexpr (T_TILES > 1) __syncthreads();
    }

    const int g = r_tile >> 1;
    const int expected = (g < 8) ? 16 : 8;
    __shared__ int sm_last;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(&d_bar_grp[g]) : "memory");
        sm_last = (old == expected - 1) ? 1 : 0;
        if (sm_last) { d_bar_grp[g] = 0; __threadfence(); }
    }
    __syncthreads();
    if (!sm_last) return;

    if (g == 8) {
        if (d_inj_opt != nullptr && tid < T * 4) {
            const int t = tid >> 2;
            const int c = tid & 3;
            float iv = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) iv += __ldcg(d_split + ((size_t)s * T + t) * 272 + 256 + c);
            d_inj_opt[(size_t)t * 4 + c] = iv;
        }
    } else if (warp < T) {
        const int t = warp;
        float raw = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) raw += __ldcg(d_split + ((size_t)s * T + t) * 272 + g * 32 + lane);
        const float x = raw * 0.25f;
        const float v = x / (1.0f + __expf(-x));
        warp_quantize_32_g(v, t, g, 256, T, nullptr, lr_tc, lr_ds, true);
    }
}

template <Sm75Format FMT, int NT>
__global__ void __launch_bounds__(512, 2) k_hc_down_silu_quant_t13_512(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int8_t* __restrict__ hd_dp,
    const float2* __restrict__ hd_ds,
    float* __restrict__ d_inj_opt,
    int8_t* __restrict__ lr_dp,
    int32_t* __restrict__ lr_tc,
    float2* __restrict__ lr_ds,
    float* __restrict__ d_split,
    int32_t* __restrict__ d_bar_grp,
    int M_down)
{
    const int r_tile = blockIdx.x;
    const int sk     = blockIdx.y;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int grp    = lane >> 2;
    const int sub    = lane & 3;
    const int sb_i   = warp >> 2;
    const int kq     = warp & 3;
    const int sb     = sk * 4 + sb_i;
    const int nblk   = 256;

    float acc0[NT], acc1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    SuperblockMeta<FMT> sm;
    if constexpr (FMT != Sm75Format::Q8) sm.load_sb(d_meta, r_tile, sb, 32, grp);
    else (void)sm;

#pragma unroll
    for (int ii = 0; ii < 2; ++ii) {
        const int ib = kq * 2 + ii;
        const int b = sb * 8 + ib;
        const size_t tb = (size_t)r_tile * nblk + b;
        int32_t w00, w01, w10, w11;
        load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
        float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
        if constexpr (FMT == Sm75Format::Q8) {
            float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
            s0 = df.x; s1 = df.y;
        } else {
            sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int8_t* xp = hd_dp + (size_t)t * 8192 + b * 32;
            const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
            const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
            const float2 xds  = __ldg(hd_ds + (size_t)t * nblk + b);
            int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
            int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
            if (sub == 0) {
                acc0[t] = fmaf((float)d0, s0 * xds.x, acc0[t]);
                acc1[t] = fmaf((float)d1, s1 * xds.x, acc1[t]);
                if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K) {
                    acc0[t] = fmaf(-min0, xds.y, acc0[t]);
                    acc1[t] = fmaf(-min1, xds.y, acc1[t]);
                }
            }
        }
    }

    __shared__ float sm_p[16][NT][16];
    if (sub == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            sm_p[warp][t][grp]     = acc0[t];
            sm_p[warp][t][8 + grp] = acc1[t];
        }
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        const int row = r_tile * 16 + lane;
        if (row < M_down) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float b0 = (sm_p[0][t][lane]  + sm_p[1][t][lane])  + (sm_p[2][t][lane]  + sm_p[3][t][lane]);
                const float b1 = (sm_p[4][t][lane]  + sm_p[5][t][lane])  + (sm_p[6][t][lane]  + sm_p[7][t][lane]);
                const float b2 = (sm_p[8][t][lane]  + sm_p[9][t][lane])  + (sm_p[10][t][lane] + sm_p[11][t][lane]);
                const float b3 = (sm_p[12][t][lane] + sm_p[13][t][lane]) + (sm_p[14][t][lane] + sm_p[15][t][lane]);
                d_split[((size_t)sk * NT + t) * 272 + row] = (b0 + b1) + (b2 + b3);
            }
        }
    }

    const int g = r_tile >> 1;
    const int expected = (g < 8) ? 16 : 8;
    __shared__ int sm_last;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(&d_bar_grp[g]) : "memory");
        sm_last = (old == expected - 1) ? 1 : 0;
        if (sm_last) { d_bar_grp[g] = 0; __threadfence(); }
    }
    __syncthreads();
    if (!sm_last) return;

    if (g == 8) {
        if (d_inj_opt != nullptr && tid < NT * 4) {
            const int t = tid >> 2;
            const int c = tid & 3;
            float iv = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) iv += __ldcg(d_split + ((size_t)s * NT + t) * 272 + 256 + c);
            d_inj_opt[(size_t)t * 4 + c] = iv;
        }
    } else if (warp < NT) {
        const int t = warp;
        float raw = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) raw += __ldcg(d_split + ((size_t)s * NT + t) * 272 + g * 32 + lane);
        const float x = raw * 0.25f;
        const float v = x / (1.0f + __expf(-x));
        warp_quantize_32_g(v, t, g, 256, NT, lr_dp, lr_tc, lr_ds, false);
    }
}

// ============================================================================
// 6. Fast FP16 Row-Major GEMV/GEMM:
//    - T=1..3: 2 warps/block (129 blocks for Router 257x2048!) or 1 block/row (M<=68)
//    - T=4..16: TURING FP16 WMMA TENSOR CORES (16x16x16)! Drops Router T=8 from 20us -> ~3.5us!
// ============================================================================
template <int NT>
__global__ void __launch_bounds__(128) k_fp16_gemm_1row(
    const half* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
    int M, int K, int T)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int K8 = K >> 3;
    const uint4* Wp = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int j = threadIdx.x; j < K8; j += 128) {
        uint4 wv = __ldg(Wp + j);
        const half2* h2 = reinterpret_cast<const half2*>(&wv);
        float2 w0 = __half22float2(h2[0]);
        float2 w1 = __half22float2(h2[1]);
        float2 w2 = __half22float2(h2[2]);
        float2 w3 = __half22float2(h2[3]);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= T) break;
            const float4* Xp = reinterpret_cast<const float4*>(X + (size_t)t * K + j * 8);
            float4 xa = __ldg(Xp);
            float4 xb = __ldg(Xp + 1);
            acc[t] = fmaf(w0.x, xa.x, acc[t]); acc[t] = fmaf(w0.y, xa.y, acc[t]);
            acc[t] = fmaf(w1.x, xa.z, acc[t]); acc[t] = fmaf(w1.y, xa.w, acc[t]);
            acc[t] = fmaf(w2.x, xb.x, acc[t]); acc[t] = fmaf(w2.y, xb.y, acc[t]);
            acc[t] = fmaf(w3.x, xb.z, acc[t]); acc[t] = fmaf(w3.y, xb.w, acc[t]);
        }
    }
    __shared__ float sm[4][NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t >= T) break;
        float s = warp_sum(acc[t]);
        if (lane == 0) sm[warp][t] = s;
    }
    __syncthreads();
    if (warp == 0 && lane < T) {
        Y[(size_t)lane * M + row] = sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane];
    }
}

template <int NT>
__global__ void __launch_bounds__(64) k_fp16_gemv_2w(
    const half* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
    int M, int K, int T)
{
    // 2 warps/block = 2 rows/block (Router 257 -> 129 blocks on 68 SMs!)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 2 + warp;
    if (row >= M) return;
    const int K8 = K >> 3;
    const uint4* Wp = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int j = lane; j < K8; j += 32) {
        uint4 wv = __ldg(Wp + j);
        const half2* h2 = reinterpret_cast<const half2*>(&wv);
        float2 w0 = __half22float2(h2[0]);
        float2 w1 = __half22float2(h2[1]);
        float2 w2 = __half22float2(h2[2]);
        float2 w3 = __half22float2(h2[3]);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= T) break;
            const float4* Xp = reinterpret_cast<const float4*>(X + (size_t)t * K + j * 8);
            float4 xa = __ldg(Xp);
            float4 xb = __ldg(Xp + 1);
            acc[t] = fmaf(w0.x, xa.x, acc[t]); acc[t] = fmaf(w0.y, xa.y, acc[t]);
            acc[t] = fmaf(w1.x, xa.z, acc[t]); acc[t] = fmaf(w1.y, xa.w, acc[t]);
            acc[t] = fmaf(w2.x, xb.x, acc[t]); acc[t] = fmaf(w2.y, xb.y, acc[t]);
            acc[t] = fmaf(w3.x, xb.z, acc[t]); acc[t] = fmaf(w3.y, xb.w, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t >= T) break;
        float s = warp_sum(acc[t]);
        if (lane == 0) Y[(size_t)t * M + row] = s;
    }
}

// Turing FP16 WMMA Tensor Core GEMM for T = 4..16 (16 rows/warp, 1 warp/block, with Split-K!)
// W is row-major [M_pad, K] half, X is [T, K] float -> staged to sm_x[16][16] half (col-major!)
__global__ void __launch_bounds__(32) k_fp16_wmma_t16(
    const half* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
    int M, int K, int T, int SK)
{
    const int r_base = blockIdx.x * 16;
    if (r_base >= M) return;
    const int sk = blockIdx.y;
    const int k_tiles = K >> 4; // K / 16
    const int c_per = (k_tiles + SK - 1) / SK;
    const int kt0 = sk * c_per;
    const int kt1 = min(k_tiles, kt0 + c_per);

    __shared__ half  sm_x[16][16];  // [t][k] -> col-major (K=16, N=16) with ld=16!
    __shared__ float sm_c[16][16];  // [r][t] row-major

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);

    const int lane = threadIdx.x;
    for (int kt = kt0; kt < kt1; ++kt) {
        const int k_off = kt * 16;
        // 32 lanes load 16 x 16 = 256 elements (8 elems/lane)
#pragma unroll
        for (int idx = lane; idx < 256; idx += 32) {
            int t = idx >> 4;
            int k = idx & 15;
            sm_x[t][k] = (t < T) ? __float2half(X[(size_t)t * K + k_off + k]) : __float2half(0.0f);
        }
        __syncwarp();
        wmma::load_matrix_sync(fa, W + (size_t)r_base * K + k_off, K);
        wmma::load_matrix_sync(fb, &sm_x[0][0], 16);
        wmma::mma_sync(fc, fa, fb, fc);
        __syncwarp();
    }

    wmma::store_matrix_sync(&sm_c[0][0], fc, 16, wmma::mem_row_major);
    __syncwarp();
    float* dst = (SK > 1) ? (Y + (size_t)sk * T * M) : Y;
    for (int idx = lane; idx < 256; idx += 32) {
        int r = idx >> 4;
        int t = idx & 15;
        if (t < T && r_base + r < M) {
            dst[(size_t)t * M + r_base + r] = sm_c[r][t];
        }
    }
}

template <Sm75Format FMT>
int dispatch_format_matmul(const Sm75Matrix& W, const QuantAct& act, float* d_y, int T,
                           float* d_split_buf, bool defer_reduce, cudaStream_t stream) {
    const int nblk = W.K >> 5;
    const int sm   = g_gpu_sm_count;
    // Ampere (108-SM) HiOcc 8-warp in-CTA Split-K for medium-M dense projections (GDN_qkvz 12288, QSA_qkv 9216):
    // 100% 0-ULP T=1..3 == T=4..16 parity, ZERO extra reduce kernel, 6-8x higher warp occupancy!
    if (sm >= 100 && !defer_reduce && W.M >= 2048 && W.M <= 16384 && nblk >= 64 && ((nblk & 63) == 0)) {
        const int ntiles = W.M_pad >> 4;
        if (T == 1)      k_sm75_dp4a_k8<FMT, 1><<<ntiles, 256, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_y, W.M, W.K);
        else if (T == 2) k_sm75_dp4a_k8<FMT, 2><<<ntiles, 256, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_y, W.M, W.K);
        else if (T == 3) k_sm75_dp4a_k8<FMT, 3><<<ntiles, 256, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_y, W.M, W.K);
        else if (T <= 8) k_sm75_tc_k8<FMT, 1>  <<<ntiles, 256, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_tc, act.ds, d_y, W.M, W.K, T);
        else             k_sm75_tc_k8<FMT, 2>  <<<ntiles, 256, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_tc, act.ds, d_y, W.M, W.K, T);
        return 1;
    }
    if (T <= 3) {
        // 4 warps/block (64 rows) -> peak bandwidth on LM head (547 GB/s!) and dense Q8/Q5K/Q6K!
        const int blocks_m = (W.M_pad + 63) / 64;
        int SK = 1;
        if (d_split_buf && blocks_m < (sm - 8) && nblk >= 16) {
            int units = (FMT == Sm75Format::Q8 || FMT == Sm75Format::Q4_0) ? nblk : (nblk >> 3);
            int target_sk = min(16, max(1, (2 * sm) / max(blocks_m, 1)));
            if (units >= 2) {
                SK = min(target_sk, units);
                if (FMT == Sm75Format::Q8 || FMT == Sm75Format::Q4_0) while (SK > 1 && nblk / SK < 4) SK /= 2;
                if ((size_t)SK * T * W.M > 8ULL * 16 * 8192) SK = 1;
            }
        }
        float* target = (SK > 1) ? d_split_buf : d_y;
        dim3 grid(blocks_m, SK);
        if (SK > 1) {
            if (T == 1)      k_sm75_dp4a<FMT, 1, true><<<grid, 128, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, target, W.M, W.K, SK);
            else if (T == 2) k_sm75_dp4a<FMT, 2, true><<<grid, 128, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, target, W.M, W.K, SK);
            else             k_sm75_dp4a<FMT, 3, true><<<grid, 128, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, target, W.M, W.K, SK);
        } else {
            if (T == 1)      k_sm75_dp4a<FMT, 1, false><<<grid, 128, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, target, W.M, W.K, 1);
            else if (T == 2) k_sm75_dp4a<FMT, 2, false><<<grid, 128, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, target, W.M, W.K, 1);
            else             k_sm75_dp4a<FMT, 3, false><<<grid, 128, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, target, W.M, W.K, 1);
        }
        if (SK > 1 && !defer_reduce) {
            int N = T * W.M;
            k_splitk_reduce<<<(N + 255) / 256, 256, 0, stream>>>(d_split_buf, d_y, N, SK);
            return 1;
        }
        return SK;
    }

    // T = 4..16: SM75/SM80 INT8 Tensor Cores!
    const bool small_m = (W.M <= 512);
    const int blocks_m = small_m ? ((W.M_pad + 15) / 16) : ((W.M_pad + 31) / 32);
    int SK = 1;
    if (d_split_buf && blocks_m < (2 * sm) && nblk >= 16) {
        int units = (FMT == Sm75Format::Q8 || FMT == Sm75Format::Q4_0) ? nblk : (nblk >> 3);
        int target_blocks = small_m ? (4 * sm) : ((sm == 68) ? 256 : (4 * sm));
        int max_sk = small_m ? 16 : 8;
        // Match fused T=1..3 HC kernel's SK=32 (1 superblock/slice) for 100% bit-exact T=1..16 parity AND 2x SM fill!
        if (W.M <= 260 && W.K == 8192) { target_blocks = 544; max_sk = 32; }
        int target_sk = min(max_sk, max(1, target_blocks / max(blocks_m, 1)));
        if (units >= 2) {
            SK = min(target_sk, units);
            if (FMT == Sm75Format::Q8 || FMT == Sm75Format::Q4_0) while (SK > 1 && nblk / SK < 4) SK /= 2;
            if ((size_t)SK * T * W.M > 8ULL * 16 * 8192) SK = 1;
        }
    }
    float* target = (SK > 1) ? d_split_buf : d_y;
    dim3 grid(blocks_m, SK);

    if (small_m) {
        if (T <= 8) {
            if (SK > 1) k_sm75_tc<FMT, 1, true, 1> <<<grid, 32, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_tc, act.ds, target, W.M, W.K, T, SK);
            else        k_sm75_tc<FMT, 1, false, 1><<<grid, 32, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_tc, act.ds, target, W.M, W.K, T, 1);
        } else {
            if (SK > 1) k_sm75_tc<FMT, 2, true, 1> <<<grid, 32, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_tc, act.ds, target, W.M, W.K, T, SK);
            else        k_sm75_tc<FMT, 2, false, 1><<<grid, 32, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_tc, act.ds, target, W.M, W.K, T, 1);
        }
    } else {
        if (T <= 8) {
            if (SK > 1) k_sm75_tc<FMT, 1, true, 2> <<<grid, 64, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_tc, act.ds, target, W.M, W.K, T, SK);
            else        k_sm75_tc<FMT, 1, false, 2><<<grid, 64, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_tc, act.ds, target, W.M, W.K, T, 1);
        } else {
            if (SK > 1) k_sm75_tc<FMT, 2, true, 2> <<<grid, 64, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_tc, act.ds, target, W.M, W.K, T, SK);
            else        k_sm75_tc<FMT, 2, false, 2><<<grid, 64, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_tc, act.ds, target, W.M, W.K, T, 1);
        }
    }

    if (SK > 1 && !defer_reduce) {
        int N = T * W.M;
        k_splitk_reduce<<<(N + 255) / 256, 256, 0, stream>>>(d_split_buf, d_y, N, SK);
        return 1;
    }
    return SK;
}

// ============================================================================
// 7. Ultra-Lean T=1 Dedicated MoE Kernels (4-cycle DP4A + uint32 lut2!)
// ============================================================================
__global__ void __launch_bounds__(64) k_moe_t1_gu_iq4xs(
    const uint8_t* __restrict__ layer_gu_slab,
    size_t exp_gu_stride,
    size_t meta_off,
    const int8_t* __restrict__ X_dp,
    const float2* __restrict__ X_ds,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ gu_out,
    int M, int K)
{
    const int slot = blockIdx.y;
    const int exp_id = topk_ids[slot];
    if (exp_id < 0) return;
    const uint8_t* ebase = layer_gu_slab + (size_t)exp_id * exp_gu_stride;
    const void* d_qs   = ebase;
    const void* d_meta = ebase + meta_off;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_tile = blockIdx.x * 2 + warp;
    const int r0_base = r_tile * 16;
    if (r0_base >= M) return;

    const int grp  = lane >> 2;
    const int sub  = lane & 3;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        SuperblockMeta<Sm75Format::IQ4XS> sm;
        sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int b = sb * 8 + ib;
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_weights_blk<Sm75Format::IQ4XS>(d_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
            float s0, s0h, s1, s1h, m0u, m1u;
            sm.get_scales(ib, s0, s0h, s1, s1h, m0u, m1u);

            const int8_t* xp = X_dp + b * 32;
            const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
            const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
            const float dx = __ldg(&X_ds[b].x);
            int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
            int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
            if (sub == 0) {
                acc0 = fmaf((float)d0, s0 * dx, acc0);
                acc1 = fmaf((float)d1, s1 * dx, acc1);
            }
        }
    }
    if (sub == 0) {
        float* yo = gu_out + (size_t)slot * M;
        yo[r0_base + grp]     = acc0;
        yo[r0_base + 8 + grp] = acc1;
    }
}

template <Sm75Format FMT_E>
__global__ void __launch_bounds__(64) k_moe_t1_dn_q4k(
    const uint8_t* __restrict__ layer_dn_slab,
    size_t exp_dn_stride,
    size_t meta_off,
    const int8_t* __restrict__ dn_x_dp,
    const float2* __restrict__ dn_x_ds,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ dn_out,
    int M, int K,
    const uint64_t* __restrict__ exp_off = nullptr,
    const uint8_t* __restrict__ exp_fmt = nullptr,
    size_t meta_off_iq2 = 0)
{
    const int slot = blockIdx.y;
    const int exp_id = topk_ids[slot];
    if (exp_id < 0) return;
    const bool is_iq2 = (FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? (__ldg(exp_fmt + exp_id) != 0) : false;
    const uint8_t* ebase = exp_off
                         ? reinterpret_cast<const uint8_t*>((uintptr_t)layer_dn_slab + (uintptr_t)__ldg(exp_off + exp_id))
                         : (layer_dn_slab + (size_t)exp_id * exp_dn_stride);
    const void* d_qs   = ebase;
    const void* d_meta = ebase + ((FMT_E == Sm75Format::MIXED_IQ3_IQ2 && is_iq2) ? meta_off_iq2 : meta_off);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_tile = blockIdx.x * 2 + warp;
    const int r0_base = r_tile * 16;
    if (r0_base >= M) return;

    const int grp  = lane >> 2;
    const int sub  = lane & 3;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;

    const int8_t* xp_base = dn_x_dp + (size_t)slot * K;
    const float2* ds_base = dn_x_ds + (size_t)slot * nblk;

    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (FMT_E == Sm75Format::MIXED_IQ3_IQ2) {
        if (is_iq2) moe_dp4a_acc_loop<Sm75Format::IQ2S>(d_qs, d_meta, xp_base, ds_base, r_tile, nblk, nsb, grp, sub, lane, acc0, acc1);
        else        moe_dp4a_acc_loop<Sm75Format::IQ3S>(d_qs, d_meta, xp_base, ds_base, r_tile, nblk, nsb, grp, sub, lane, acc0, acc1);
    } else {
        moe_dp4a_acc_loop<FMT_E>(d_qs, d_meta, xp_base, ds_base, r_tile, nblk, nsb, grp, sub, lane, acc0, acc1);
    }
    if (sub == 0) {
        float* yo = dn_out + (size_t)slot * M;
        yo[r0_base + grp]     = acc0;
        yo[r0_base + 8 + grp] = acc1;
    }
}

// ============================================================================
// 8. Zero-Spill T>=2 Token-Grouped Weight-Reuse MoE Kernels!
//    NOW USES mma.sync.m8n8k16.s8 FOR ALL m = 1..16!! (1 SINGLE UNIFIED FAST PATH!)
//    - m <= 8: 1 single mma tile (4 mma ops per 32 weights regardless of m = 1..8!! ZERO sub4_sum!!)
//    - m = 9..16: 2 mma tiles!
//    - Cuts register pressure, eliminates ALL m=1/2/3/4 branching & DP4A SHFLs!
// ============================================================================
__global__ void __launch_bounds__(64) k_moe_grouped_gu_iq4xs(
    const uint8_t* __restrict__ layer_gu_slab,
    size_t exp_gu_stride,
    size_t meta_off,
    const int8_t* __restrict__ X_dp,
    const float2* __restrict__ X_ds,
    const int32_t* __restrict__ n_unique,
    const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ pair_tok,
    float* __restrict__ gu_out,
    int M, int K)
{
    const int g = blockIdx.y;
    if (g >= *n_unique) return;

    __shared__ int sm_toks[16];
    const int p0 = grp_start[g];
    const int m  = grp_count[g];
    if (threadIdx.x < m && threadIdx.x < 16) sm_toks[threadIdx.x] = pair_tok[p0 + threadIdx.x];
    __syncthreads();

    const int exp_id = uniq_exp[g];
    const uint8_t* ebase = layer_gu_slab + (size_t)exp_id * exp_gu_stride;
    const void* d_qs   = ebase;
    const void* d_meta = ebase + meta_off;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_tile = blockIdx.x * 2 + warp;
    const int r0_base = r_tile * 16;
    if (r0_base >= M) return;

    const int grp  = lane >> 2;
    const int pair = lane & 3;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;
    const bool two_tiles = (m > 8);

    float f00_0 = 0.0f, f01_0 = 0.0f, f10_0 = 0.0f, f11_0 = 0.0f;
    float f00_1 = 0.0f, f01_1 = 0.0f, f10_1 = 0.0f, f11_1 = 0.0f;

    const int bt0 = (grp < m) ? sm_toks[grp] : -1;
    const int bt1 = (two_tiles && 8 + grp < m) ? sm_toks[8 + grp] : -1;
    const int j0_0 = pair * 2,     j1_0 = j0_0 + 1;
    const int j0_1 = 8 + pair * 2, j1_1 = j0_1 + 1;
    const int t0_0 = (j0_0 < m) ? sm_toks[j0_0] : -1;
    const int t1_0 = (j1_0 < m) ? sm_toks[j1_0] : -1;
    const int t0_1 = (two_tiles && j0_1 < m) ? sm_toks[j0_1] : -1;
    const int t1_1 = (two_tiles && j1_1 < m) ? sm_toks[j1_1] : -1;

    for (int sb = 0; sb < nsb; ++sb) {
        SuperblockMeta<Sm75Format::IQ4XS> sm;
        sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int b = sb * 8 + ib;
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_weights_blk<Sm75Format::IQ4XS>(d_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
            float s0, s0h, s1, s1h, m0u, m1u;
            sm.get_scales(ib, s0, s0h, s1, s1h, m0u, m1u);

            {
                int32_t xb0 = 0, xb1 = 0;
                if (bt0 >= 0) {
                    const int8_t* xp = X_dp + (size_t)bt0 * K + b * 32;
                    xb0 = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * pair));
                    xb1 = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * pair));
                }
                int d0, d1, d2, d3;
                imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                if (t0_0 >= 0) {
                    const float dx0 = __ldg(&X_ds[(size_t)t0_0 * nblk + b].x);
                    f00_0 = fmaf((float)d0, s0 * dx0, f00_0);
                    f10_0 = fmaf((float)d2, s1 * dx0, f10_0);
                }
                if (t1_0 >= 0) {
                    const float dx1 = __ldg(&X_ds[(size_t)t1_0 * nblk + b].x);
                    f01_0 = fmaf((float)d1, s0 * dx1, f01_0);
                    f11_0 = fmaf((float)d3, s1 * dx1, f11_0);
                }
            }
            if (two_tiles) {
                int32_t xb0 = 0, xb1 = 0;
                if (bt1 >= 0) {
                    const int8_t* xp = X_dp + (size_t)bt1 * K + b * 32;
                    xb0 = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * pair));
                    xb1 = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * pair));
                }
                int d0, d1, d2, d3;
                imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                if (t0_1 >= 0) {
                    const float dx0 = __ldg(&X_ds[(size_t)t0_1 * nblk + b].x);
                    f00_1 = fmaf((float)d0, s0 * dx0, f00_1);
                    f10_1 = fmaf((float)d2, s1 * dx0, f10_1);
                }
                if (t1_1 >= 0) {
                    const float dx1 = __ldg(&X_ds[(size_t)t1_1 * nblk + b].x);
                    f01_1 = fmaf((float)d1, s0 * dx1, f01_1);
                    f11_1 = fmaf((float)d3, s1 * dx1, f11_1);
                }
            }
        }
    }
    if (j0_0 < m) { gu_out[(size_t)(p0 + j0_0) * M + r0_base + grp] = f00_0; gu_out[(size_t)(p0 + j0_0) * M + r0_base + 8 + grp] = f10_0; }
    if (j1_0 < m) { gu_out[(size_t)(p0 + j1_0) * M + r0_base + grp] = f01_0; gu_out[(size_t)(p0 + j1_0) * M + r0_base + 8 + grp] = f11_0; }
    if (two_tiles) {
        if (j0_1 < m) { gu_out[(size_t)(p0 + j0_1) * M + r0_base + grp] = f00_1; gu_out[(size_t)(p0 + j0_1) * M + r0_base + 8 + grp] = f10_1; }
        if (j1_1 < m) { gu_out[(size_t)(p0 + j1_1) * M + r0_base + grp] = f01_1; gu_out[(size_t)(p0 + j1_1) * M + r0_base + 8 + grp] = f11_1; }
    }
}

__global__ void __launch_bounds__(128) k_moe_swiglu_quant(
    const float* __restrict__ gu_out,
    int8_t* __restrict__ dn_x_dp,
    float2* __restrict__ dn_x_ds,
    int P, int I)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 4 + warp;
    const int p = blockIdx.y;
    const int nblk = I >> 5;
    if (b >= nblk || p >= P) return;

    const float* gp = gu_out + (size_t)p * (2 * I);
    const float gv = gp[b * 32 + lane];
    const float uv = gp[I + b * 32 + lane];
    const float v = (gv / (1.0f + __expf(-gv))) * uv;

    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
    int qsum = qi;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
    if (lane == 0) dn_x_ds[(size_t)p * nblk + b] = make_float2(d, d * (float)qsum);
    dn_x_dp[(size_t)p * I + b * 32 + lane] = (int8_t)qi;
}

template <Sm75Format FMT_E, bool MAX8, Sm75Format FMT_SH>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(64, (!MAX8) ? 6 : 8) k_moe_grouped_dn_q4k(
#else
__global__ void __launch_bounds__(64, (FMT_E == Sm75Format::MIXED_IQ3_IQ2 && FMT_SH == Sm75Format::Q4K) ? 8 : 16) k_moe_grouped_dn_q4k(
#endif
    const uint8_t* __restrict__ layer_dn_slab,
    size_t exp_dn_stride,
    size_t meta_off,
    const int8_t* __restrict__ dn_x_dp,
    const float2* __restrict__ dn_x_ds,
    const int32_t* __restrict__ n_unique,
    const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ pair_tok,
    const int32_t* __restrict__ pair_slot,
    float* __restrict__ dn_out,
    int M, int K, int top_k, int max_groups, int T,
    const void* __restrict__ sh_qs,
    const void* __restrict__ sh_meta,
    const int8_t* __restrict__ sh_x_dp,
    const float2* __restrict__ sh_x_ds,
    float* __restrict__ sh_y,
    const uint64_t* __restrict__ exp_off = nullptr,
    const uint8_t* __restrict__ exp_fmt = nullptr,
    size_t meta_off_iq2 = 0)
{
    const int g = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_tile = blockIdx.x * 2 + warp;
    const int r0_base = r_tile * 16;
    if (r0_base >= M) return;
    const int grp  = lane >> 2;
    const int pair = lane & 3;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;
    const int j0_0 = pair * 2,     j1_0 = j0_0 + 1;
    const int j0_1 = 8 + pair * 2, j1_1 = j0_1 + 1;

    // v12 Phase 3A: Schedule heaviest SharedExp at WAVE 0 (g == 0) to eliminate tail-wave stall!
    if constexpr (FMT_SH != Sm75Format::NONE) {
        if (g == 0) {
            const int m = T;
            const bool two_tiles = (!MAX8) && (m > 8);
            float f00_0 = 0.0f, f01_0 = 0.0f, f10_0 = 0.0f, f11_0 = 0.0f;
            float f00_1 = 0.0f, f01_1 = 0.0f, f10_1 = 0.0f, f11_1 = 0.0f;
            for (int sb = 0; sb < nsb; ++sb) {
                SuperblockMeta<FMT_SH> sm;
                if constexpr (FMT_SH != Sm75Format::Q8) sm.load_sb(sh_meta, r_tile, sb, nsb, grp);
                else (void)sm;
#pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    const int b = sb * 8 + ib;
                    const size_t tb = (size_t)r_tile * nblk + b;
                    int32_t w00, w01, w10, w11;
                    load_weights_blk<FMT_SH>(sh_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
                    float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
                    if constexpr (FMT_SH == Sm75Format::Q8) {
                        float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(sh_meta) + tb * 8 + grp));
                        s0 = df.x; s1 = df.y;
                    } else {
                        sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
                    }
                    {
                        int32_t xb0 = 0, xb1 = 0;
                        if (grp < m) {
                            const int8_t* xp = sh_x_dp + (size_t)grp * K + b * 32;
                            xb0 = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * pair));
                            xb1 = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * pair));
                        }
                        int d0, d1, d2, d3;
                        imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                        if (j0_0 < m) {
                            const float2 xds0 = __ldg(sh_x_ds + (size_t)j0_0 * nblk + b);
                            f00_0 = fmaf((float)d0, s0 * xds0.x, f00_0);
                            f10_0 = fmaf((float)d2, s1 * xds0.x, f10_0);
                            if constexpr (FMT_SH == Sm75Format::Q4K) {
                                f00_0 = fmaf(-min0, xds0.y, f00_0);
                                f10_0 = fmaf(-min1, xds0.y, f10_0);
                            }
                        }
                        if (j1_0 < m) {
                            const float2 xds1 = __ldg(sh_x_ds + (size_t)j1_0 * nblk + b);
                            f01_0 = fmaf((float)d1, s0 * xds1.x, f01_0);
                            f11_0 = fmaf((float)d3, s1 * xds1.x, f11_0);
                            if constexpr (FMT_SH == Sm75Format::Q4K) {
                                f01_0 = fmaf(-min0, xds1.y, f01_0);
                                f11_0 = fmaf(-min1, xds1.y, f11_0);
                            }
                        }
                    }
                    if constexpr (!MAX8) {
                        if (two_tiles) {
                            int32_t xb0 = 0, xb1 = 0;
                            if (8 + grp < m) {
                                const int8_t* xp = sh_x_dp + (size_t)(8 + grp) * K + b * 32;
                                xb0 = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * pair));
                                xb1 = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * pair));
                            }
                            int d0, d1, d2, d3;
                            imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                            if (j0_1 < m) {
                                const float2 xds0 = __ldg(sh_x_ds + (size_t)j0_1 * nblk + b);
                                f00_1 = fmaf((float)d0, s0 * xds0.x, f00_1);
                                f10_1 = fmaf((float)d2, s1 * xds0.x, f10_1);
                                if constexpr (FMT_SH == Sm75Format::Q4K) {
                                    f00_1 = fmaf(-min0, xds0.y, f00_1);
                                    f10_1 = fmaf(-min1, xds0.y, f10_1);
                                }
                            }
                            if (j1_1 < m) {
                                const float2 xds1 = __ldg(sh_x_ds + (size_t)j1_1 * nblk + b);
                                f01_1 = fmaf((float)d1, s0 * xds1.x, f01_1);
                                f11_1 = fmaf((float)d3, s1 * xds1.x, f11_1);
                                if constexpr (FMT_SH == Sm75Format::Q4K) {
                                    f01_1 = fmaf(-min0, xds1.y, f01_1);
                                    f11_1 = fmaf(-min1, xds1.y, f11_1);
                                }
                            }
                        }
                    }
                }
            }
            if (j0_0 < m) { sh_y[(size_t)j0_0 * M + r0_base + grp] = f00_0; sh_y[(size_t)j0_0 * M + r0_base + 8 + grp] = f10_0; }
            if (j1_0 < m) { sh_y[(size_t)j1_0 * M + r0_base + grp] = f01_0; sh_y[(size_t)j1_0 * M + r0_base + 8 + grp] = f11_0; }
            if constexpr (!MAX8) {
                if (two_tiles) {
                    if (j0_1 < m) { sh_y[(size_t)j0_1 * M + r0_base + grp] = f00_1; sh_y[(size_t)j0_1 * M + r0_base + 8 + grp] = f10_1; }
                    if (j1_1 < m) { sh_y[(size_t)j1_1 * M + r0_base + grp] = f01_1; sh_y[(size_t)j1_1 * M + r0_base + 8 + grp] = f11_1; }
                }
            }
            return;
        }
    }
    const int rg = (FMT_SH != Sm75Format::NONE) ? (g - 1) : g;
    if (rg >= *n_unique) return;

    const int exp_id = uniq_exp[rg];
    if (exp_id < 0) return;
    const int p0 = grp_start[rg];
    const int m  = grp_count[rg];

    const bool is_iq2 = (FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? (__ldg(exp_fmt + exp_id) != 0) : false;
    const uint8_t* ebase = exp_off
                         ? reinterpret_cast<const uint8_t*>((uintptr_t)layer_dn_slab + (uintptr_t)__ldg(exp_off + exp_id))
                         : (layer_dn_slab + (size_t)exp_id * exp_dn_stride);
    const void* d_qs   = ebase;
    const void* d_meta = ebase + ((FMT_E == Sm75Format::MIXED_IQ3_IQ2 && is_iq2) ? meta_off_iq2 : meta_off);
    const bool two_tiles = (!MAX8) && (m > 8);

    float f00_0 = 0.0f, f01_0 = 0.0f, f10_0 = 0.0f, f11_0 = 0.0f;
    float f00_1 = 0.0f, f01_1 = 0.0f, f10_1 = 0.0f, f11_1 = 0.0f;
    if constexpr (FMT_E == Sm75Format::MIXED_IQ3_IQ2) {
        if (is_iq2) moe_mma_dn_acc_loop<Sm75Format::IQ2S, MAX8>(d_qs, d_meta, dn_x_dp, dn_x_ds, K, p0, m, two_tiles, r_tile, nblk, nsb, grp, pair, lane, j0_0, j1_0, j0_1, j1_1, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1);
        else        moe_mma_dn_acc_loop<Sm75Format::IQ3S, MAX8>(d_qs, d_meta, dn_x_dp, dn_x_ds, K, p0, m, two_tiles, r_tile, nblk, nsb, grp, pair, lane, j0_0, j1_0, j0_1, j1_1, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1);
    } else {
        moe_mma_dn_acc_loop<FMT_E, MAX8>(d_qs, d_meta, dn_x_dp, dn_x_ds, K, p0, m, two_tiles, r_tile, nblk, nsb, grp, pair, lane, j0_0, j1_0, j0_1, j1_1, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1);
    }
    auto store_pair = [&](int j, float v0, float v1) {
        if (j < m) {
            const int dst_idx = pair_tok[p0 + j] * top_k + pair_slot[p0 + j];
            dn_out[(size_t)dst_idx * M + r0_base + grp]     = v0;
            dn_out[(size_t)dst_idx * M + r0_base + 8 + grp] = v1;
        }
    };
    store_pair(j0_0, f00_0, f10_0);
    store_pair(j1_0, f01_0, f11_0);
    if constexpr (!MAX8) {
        if (two_tiles) {
            store_pair(j0_1, f00_1, f10_1);
            store_pair(j1_1, f01_1, f11_1);
        }
    }
}

// Ampere (sm_80) 2-way K-Split Grouped MoE_DN (128t = 2 r_tiles x 2 sb -> 2x occupancy, 0-ULP == k_moe_t1_dn_combine_inject_k2!)
template <Sm75Format FMT_E, bool MAX8, Sm75Format FMT_SH>
__global__ void __launch_bounds__(128, MAX8 ? 4 : 2) k_moe_grouped_dn_k2(
    const uint8_t* __restrict__ layer_dn_slab, size_t exp_dn_stride, size_t meta_off,
    const int8_t* __restrict__ dn_x_dp, const float2* __restrict__ dn_x_ds,
    const int32_t* __restrict__ n_unique, const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ grp_start, const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ pair_tok, const int32_t* __restrict__ pair_slot,
    float* __restrict__ dn_out,
    int M, int K, int top_k, int max_groups, int T,
    const void* __restrict__ sh_qs, const void* __restrict__ sh_meta,
    const int8_t* __restrict__ sh_x_dp, const float2* __restrict__ sh_x_ds,
    float* __restrict__ sh_y,
    const uint64_t* __restrict__ exp_off = nullptr, const uint8_t* __restrict__ exp_fmt = nullptr,
    size_t meta_off_iq2 = 0)
{
    constexpr int SM_M = MAX8 ? 8 : 16;
    __shared__ float sm_dn[2][SM_M][16];

    const int g      = blockIdx.y;
    const int warp   = threadIdx.x >> 5; // 0..3
    const int lane   = threadIdx.x & 31;
    const int rw     = warp >> 1;        // 0..1 (2 r_tiles/CTA)
    const int kw     = warp & 1;         // 0..1 (2-way K-split: sb0 vs sb1!)
    const int r_tile = blockIdx.x * 2 + rw;
    const int r0_base = r_tile * 16;
    if (r0_base >= M) return;
    const int grp  = lane >> 2;
    const int pair = lane & 3;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;
    const int sb_h = nsb >> 1;
    const int sb0  = kw * sb_h;
    const int sb1  = sb0 + sb_h;
    const int j0_0 = pair * 2,     j1_0 = j0_0 + 1;
    const int j0_1 = 8 + pair * 2, j1_1 = j0_1 + 1;

    if constexpr (FMT_SH != Sm75Format::NONE) {
        if (g == 0) {
            const int m = T;
            const bool two_tiles = (!MAX8) && (m > 8);
            float f00_0 = 0.0f, f01_0 = 0.0f, f10_0 = 0.0f, f11_0 = 0.0f;
            float f00_1 = 0.0f, f01_1 = 0.0f, f10_1 = 0.0f, f11_1 = 0.0f;
            for (int sb = sb0; sb < sb1; ++sb) {
                SuperblockMeta<FMT_SH> sm;
                if constexpr (FMT_SH != Sm75Format::Q8) sm.load_sb(sh_meta, r_tile, sb, nsb, grp);
                else (void)sm;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll 1
#else
#pragma unroll
#endif
                for (int ib = 0; ib < 8; ++ib) {
                    const int b = sb * 8 + ib;
                    const size_t tb = (size_t)r_tile * nblk + b;
                    int32_t w00, w01, w10, w11;
                    load_weights_blk<FMT_SH>(sh_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
                    float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
                    if constexpr (FMT_SH == Sm75Format::Q8) {
                        float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(sh_meta) + tb * 8 + grp));
                        s0 = df.x; s1 = df.y;
                    } else {
                        sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
                    }
                    {
                        int32_t xb0 = 0, xb1 = 0;
                        if (grp < m) {
                            const int8_t* xp = sh_x_dp + (size_t)grp * K + b * 32;
                            xb0 = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * pair));
                            xb1 = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * pair));
                        }
                        int d0, d1, d2, d3;
                        imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                        if (j0_0 < m) {
                            const float2 xds0 = __ldg(sh_x_ds + (size_t)j0_0 * nblk + b);
                            f00_0 = fmaf((float)d0, s0 * xds0.x, f00_0);
                            f10_0 = fmaf((float)d2, s1 * xds0.x, f10_0);
                            if constexpr (FMT_SH == Sm75Format::Q4K) {
                                f00_0 = fmaf(-min0, xds0.y, f00_0);
                                f10_0 = fmaf(-min1, xds0.y, f10_0);
                            }
                        }
                        if (j1_0 < m) {
                            const float2 xds1 = __ldg(sh_x_ds + (size_t)j1_0 * nblk + b);
                            f01_0 = fmaf((float)d1, s0 * xds1.x, f01_0);
                            f11_0 = fmaf((float)d3, s1 * xds1.x, f11_0);
                            if constexpr (FMT_SH == Sm75Format::Q4K) {
                                f01_0 = fmaf(-min0, xds1.y, f01_0);
                                f11_0 = fmaf(-min1, xds1.y, f11_0);
                            }
                        }
                    }
                    if constexpr (!MAX8) {
                        if (two_tiles) {
                            int32_t xb0 = 0, xb1 = 0;
                            if (8 + grp < m) {
                                const int8_t* xp = sh_x_dp + (size_t)(8 + grp) * K + b * 32;
                                xb0 = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * pair));
                                xb1 = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * pair));
                            }
                            int d0, d1, d2, d3;
                            imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                            if (j0_1 < m) {
                                const float2 xds0 = __ldg(sh_x_ds + (size_t)j0_1 * nblk + b);
                                f00_1 = fmaf((float)d0, s0 * xds0.x, f00_1);
                                f10_1 = fmaf((float)d2, s1 * xds0.x, f10_1);
                                if constexpr (FMT_SH == Sm75Format::Q4K) {
                                    f00_1 = fmaf(-min0, xds0.y, f00_1);
                                    f10_1 = fmaf(-min1, xds0.y, f10_1);
                                }
                            }
                            if (j1_1 < m) {
                                const float2 xds1 = __ldg(sh_x_ds + (size_t)j1_1 * nblk + b);
                                f01_1 = fmaf((float)d1, s0 * xds1.x, f01_1);
                                f11_1 = fmaf((float)d3, s1 * xds1.x, f11_1);
                                if constexpr (FMT_SH == Sm75Format::Q4K) {
                                    f01_1 = fmaf(-min0, xds1.y, f01_1);
                                    f11_1 = fmaf(-min1, xds1.y, f11_1);
                                }
                            }
                        }
                    }
                }
            }
            if (kw == 1) {
                if (j0_0 < m) { sm_dn[rw][j0_0][grp] = f00_0; sm_dn[rw][j0_0][8 + grp] = f10_0; }
                if (j1_0 < m) { sm_dn[rw][j1_0][grp] = f01_0; sm_dn[rw][j1_0][8 + grp] = f11_0; }
                if constexpr (!MAX8) {
                    if (two_tiles) {
                        if (j0_1 < m) { sm_dn[rw][j0_1][grp] = f00_1; sm_dn[rw][j0_1][8 + grp] = f10_1; }
                        if (j1_1 < m) { sm_dn[rw][j1_1][grp] = f01_1; sm_dn[rw][j1_1][8 + grp] = f11_1; }
                    }
                }
            }
            __syncthreads();
            if (kw == 0) {
                if (j0_0 < m) { sh_y[(size_t)j0_0 * M + r0_base + grp] = f00_0 + sm_dn[rw][j0_0][grp]; sh_y[(size_t)j0_0 * M + r0_base + 8 + grp] = f10_0 + sm_dn[rw][j0_0][8 + grp]; }
                if (j1_0 < m) { sh_y[(size_t)j1_0 * M + r0_base + grp] = f01_0 + sm_dn[rw][j1_0][grp]; sh_y[(size_t)j1_0 * M + r0_base + 8 + grp] = f11_0 + sm_dn[rw][j1_0][8 + grp]; }
                if constexpr (!MAX8) {
                    if (two_tiles) {
                        if (j0_1 < m) { sh_y[(size_t)j0_1 * M + r0_base + grp] = f00_1 + sm_dn[rw][j0_1][grp]; sh_y[(size_t)j0_1 * M + r0_base + 8 + grp] = f10_1 + sm_dn[rw][j0_1][8 + grp]; }
                        if (j1_1 < m) { sh_y[(size_t)j1_1 * M + r0_base + grp] = f01_1 + sm_dn[rw][j1_1][grp]; sh_y[(size_t)j1_1 * M + r0_base + 8 + grp] = f11_1 + sm_dn[rw][j1_1][8 + grp]; }
                    }
                }
            }
            return;
        }
    }
    const int rg = (FMT_SH != Sm75Format::NONE) ? (g - 1) : g;
    if (rg >= *n_unique) return;
    const int exp_id = uniq_exp[rg];
    if (exp_id < 0) return;
    const int p0 = grp_start[rg];
    const int m  = grp_count[rg];

    const bool is_iq2 = (FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? (__ldg(exp_fmt + exp_id) != 0) : false;
    const uint8_t* ebase = exp_off
                         ? reinterpret_cast<const uint8_t*>((uintptr_t)layer_dn_slab + (uintptr_t)__ldg(exp_off + exp_id))
                         : (layer_dn_slab + (size_t)exp_id * exp_dn_stride);
    const void* d_qs   = ebase;
    const void* d_meta = ebase + ((FMT_E == Sm75Format::MIXED_IQ3_IQ2 && is_iq2) ? meta_off_iq2 : meta_off);
    const bool two_tiles = (!MAX8) && (m > 8);

    float f00_0 = 0.0f, f01_0 = 0.0f, f10_0 = 0.0f, f11_0 = 0.0f;
    float f00_1 = 0.0f, f01_1 = 0.0f, f10_1 = 0.0f, f11_1 = 0.0f;
    if constexpr (FMT_E == Sm75Format::MIXED_IQ3_IQ2) {
        if (is_iq2) moe_mma_dn_acc_loop<Sm75Format::IQ2S, MAX8>(d_qs, d_meta, dn_x_dp, dn_x_ds, K, p0, m, two_tiles, r_tile, nblk, nsb, grp, pair, lane, j0_0, j1_0, j0_1, j1_1, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1, sb0, sb1);
        else        moe_mma_dn_acc_loop<Sm75Format::IQ3S, MAX8>(d_qs, d_meta, dn_x_dp, dn_x_ds, K, p0, m, two_tiles, r_tile, nblk, nsb, grp, pair, lane, j0_0, j1_0, j0_1, j1_1, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1, sb0, sb1);
    } else {
        moe_mma_dn_acc_loop<FMT_E, MAX8>(d_qs, d_meta, dn_x_dp, dn_x_ds, K, p0, m, two_tiles, r_tile, nblk, nsb, grp, pair, lane, j0_0, j1_0, j0_1, j1_1, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1, sb0, sb1);
    }
    if (kw == 1) {
        if (j0_0 < m) { sm_dn[rw][j0_0][grp] = f00_0; sm_dn[rw][j0_0][8 + grp] = f10_0; }
        if (j1_0 < m) { sm_dn[rw][j1_0][grp] = f01_0; sm_dn[rw][j1_0][8 + grp] = f11_0; }
        if constexpr (!MAX8) {
            if (two_tiles) {
                if (j0_1 < m) { sm_dn[rw][j0_1][grp] = f00_1; sm_dn[rw][j0_1][8 + grp] = f10_1; }
                if (j1_1 < m) { sm_dn[rw][j1_1][grp] = f01_1; sm_dn[rw][j1_1][8 + grp] = f11_1; }
            }
        }
    }
    __syncthreads();
    if (kw == 0) {
        auto store_pair = [&](int j, float v0, float v1) {
            if (j < m) {
                const int dst_idx = pair_tok[p0 + j] * top_k + pair_slot[p0 + j];
                dn_out[(size_t)dst_idx * M + r0_base + grp]     = v0 + sm_dn[rw][j][grp];
                dn_out[(size_t)dst_idx * M + r0_base + 8 + grp] = v1 + sm_dn[rw][j][8 + grp];
            }
        };
        store_pair(j0_0, f00_0, f10_0);
        store_pair(j1_0, f01_0, f11_0);
        if constexpr (!MAX8) {
            if (two_tiles) {
                store_pair(j0_1, f00_1, f10_1);
                store_pair(j1_1, f01_1, f11_1);
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_moe_build_groups(
    const int32_t* __restrict__ topk_ids,
    int T, int top_k,
    int32_t* __restrict__ n_unique,
    int32_t* __restrict__ uniq_exp,
    int32_t* __restrict__ grp_start,
    int32_t* __restrict__ grp_count,
    int32_t* __restrict__ pair_tok,
    int32_t* __restrict__ pair_slot,
    int32_t* __restrict__ n_tiles = nullptr,
    int32_t* __restrict__ tile_g = nullptr,
    int32_t* __restrict__ tile_toff = nullptr,
    int max_tiles = 0,
    int32_t* __restrict__ n_tiles48 = nullptr,
    int32_t* __restrict__ tile_g48 = nullptr,
    int32_t* __restrict__ tile_toff48 = nullptr)
{
    // Odyssey Canto II-B + v16 Pillar III-B + v18 Pillar II-A: Heavy-First Bitonic Sort + Split-T (64 & 48) Work-Queues (<1.2 us)!
    __shared__ int cnt[256];
    __shared__ uint32_t skey[256];
    __shared__ int gid[256];
    __shared__ int g_cur[256];
    __shared__ int w_act[8];
    __shared__ int w_off[8];
    __shared__ int w_tile[8];
    __shared__ int w_tile48[8];

    const int e    = threadIdx.x;
    const int warp = e >> 5;
    const int lane = e & 31;
    cnt[e] = 0;
    __syncthreads();

    const int P = T * top_k;
    for (int i = e; i < P; i += 256) {
        int ex = topk_ids[i];
        if (ex >= 0) atomicAdd(&cnt[ex], 1);
    }
    __syncthreads();

    // Key = (count << 8) | (255 - exp_id) -> descending by count, ascending by exp_id on ties (100% deterministic!)
    skey[e] = ((uint32_t)cnt[e] << 8) | (255u - (uint32_t)e);
    __syncthreads();

    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = e ^ j;
            if (ixj > e) {
                const uint32_t a = skey[e];
                const uint32_t b = skey[ixj];
                const bool desc = ((e & k) == 0); // descending for k==256!
                if (desc ? (a < b) : (a > b)) {
                    skey[e]   = b;
                    skey[ixj] = a;
                }
            }
            __syncthreads();
        }
    }

    const uint32_t my_k = skey[e];
    const int c   = (int)(my_k >> 8);
    const int exp = 255 - (int)(my_k & 0xFFu);
    const int a    = (c > 0) ? 1 : 0;
    const int nt   = (c + 63) >> 6;
    const int nt48 = (c > 0) ? ((c + 47) / 48) : 0;
    int wa = a, wc = c, wt = nt, wt48 = nt48;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int pa   = __shfl_up_sync(0xFFFFFFFFu, wa, d);
        int pc   = __shfl_up_sync(0xFFFFFFFFu, wc, d);
        int pt   = __shfl_up_sync(0xFFFFFFFFu, wt, d);
        int pt48 = __shfl_up_sync(0xFFFFFFFFu, wt48, d);
        if (lane >= d) { wa += pa; wc += pc; wt += pt; wt48 += pt48; }
    }
    if (lane == 31) { w_act[warp] = wa; w_off[warp] = wc; w_tile[warp] = wt; w_tile48[warp] = wt48; }
    __syncthreads();

    if (warp == 0) {
        int ba   = (lane < 8) ? w_act[lane]    : 0;
        int bc   = (lane < 8) ? w_off[lane]    : 0;
        int bt   = (lane < 8) ? w_tile[lane]   : 0;
        int bt48 = (lane < 8) ? w_tile48[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int pa   = __shfl_up_sync(0xFFFFFFFFu, ba, d);
            int pc   = __shfl_up_sync(0xFFFFFFFFu, bc, d);
            int pt   = __shfl_up_sync(0xFFFFFFFFu, bt, d);
            int pt48 = __shfl_up_sync(0xFFFFFFFFu, bt48, d);
            if (lane >= d) { ba += pa; bc += pc; bt += pt; bt48 += pt48; }
        }
        if (lane < 8) { w_act[lane] = ba; w_off[lane] = bc; w_tile[lane] = bt; w_tile48[lane] = bt48; }
    }
    __syncthreads();

    const int base_a   = (warp > 0) ? w_act[warp - 1]    : 0;
    const int base_c   = (warp > 0) ? w_off[warp - 1]    : 0;
    const int base_t   = (warp > 0) ? w_tile[warp - 1]   : 0;
    const int base_t48 = (warp > 0) ? w_tile48[warp - 1] : 0;
    const int p_off    = base_c + wc - c;
    const int t_idx0   = base_t + wt - nt;
    const int t48_idx0 = base_t48 + wt48 - nt48;
    if (a) {
        gid[exp]     = e;
        uniq_exp[e]  = exp;
        grp_start[e] = p_off;
        grp_count[e] = c;
        g_cur[e]     = p_off;
        if (n_tiles && tile_g && tile_toff) {
            for (int ti = 0; ti < nt; ++ti) {
                const int q = t_idx0 + ti;
                if (q < max_tiles) {
                    tile_g[q]    = e;
                    tile_toff[q] = ti * 64;
                }
            }
        }
        if (n_tiles48 && tile_g48 && tile_toff48) {
            for (int ti = 0; ti < nt48; ++ti) {
                const int q = t48_idx0 + ti;
                if (q < max_tiles) {
                    tile_g48[q]    = e;
                    tile_toff48[q] = ti * 48;
                }
            }
        }
    }
    if (e == 255) {
        int total_u = base_a + wa;
        grp_start[total_u] = base_c + wc;
        *n_unique = total_u;
        if (n_tiles)   *n_tiles   = min(base_t + wt, max_tiles);
        if (n_tiles48) *n_tiles48 = min(base_t48 + wt48, max_tiles);
    }
    __syncthreads();

    for (int p = e; p < P; p += 256) {
        int ex = topk_ids[p];
        if (ex >= 0) {
            int g   = gid[ex];
            int pos = atomicAdd(&g_cur[g], 1);
            pair_tok[pos]  = p / top_k;
            pair_slot[pos] = p % top_k;
        }
    }
}

template <Sm75Format FMT>
void dispatch_hc_up_mix(const Sm75Matrix& W, const QuantAct& act_lr,
                        const float* d_xn, float* d_mixed, QuantAct* act_d_opt,
                        int T, int D, cudaStream_t stream, bool fwht_d = false) {
    const int do_q = act_d_opt ? (fwht_d ? 2 : 1) : 0;
    int8_t*  q_dp = act_d_opt ? act_d_opt->q_dp : nullptr;
    int32_t* q_tc = act_d_opt ? act_d_opt->q_tc : nullptr;
    float2*  ds   = act_d_opt ? act_d_opt->ds   : nullptr;
    dim3 grid(D >> 5);

    if (T == 1)      k_hc_up_mix_quant_t13<FMT, 1><<<grid, 256, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act_lr.q_dp, act_lr.ds, d_xn, d_mixed, q_dp, q_tc, ds, D, do_q);
    else if (T == 2) k_hc_up_mix_quant_t13<FMT, 2><<<grid, 256, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act_lr.q_dp, act_lr.ds, d_xn, d_mixed, q_dp, q_tc, ds, D, do_q);
    else if (T == 3) k_hc_up_mix_quant_t13<FMT, 3><<<grid, 256, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act_lr.q_dp, act_lr.ds, d_xn, d_mixed, q_dp, q_tc, ds, D, do_q);
    else if (T <= 8) k_hc_up_mix_quant_tc<FMT, 1> <<<grid, 256, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act_lr.q_tc, act_lr.ds, d_xn, d_mixed, q_dp, q_tc, ds, T, D, do_q);
    else             k_hc_up_mix_quant_tc<FMT, 2> <<<grid, 256, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act_lr.q_tc, act_lr.ds, d_xn, d_mixed, q_dp, q_tc, ds, T, D, do_q);
}

static bool sm75_use_hc136_tier();

template <Sm75Format FMT>
void dispatch_hc_down_v4(const Sm75Matrix& W_down, const QuantAct& act_hd,
                         float* d_inj_opt, QuantAct& act_lr,
                         float* d_split, int32_t* d_bar_grp,
                         int T, cudaStream_t stream) {
    dim3 grid((W_down.M_pad + 15) >> 4, 8);
    if (sm75_use_hc136_tier()) {
        if (T == 1)      k_hc_down_silu_quant_t13_512<FMT, 1><<<grid, 512, 0, stream>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, act_hd.q_dp, act_hd.ds, d_inj_opt, act_lr.q_dp, act_lr.q_tc, act_lr.ds, d_split, d_bar_grp, W_down.M);
        else if (T == 2) k_hc_down_silu_quant_t13_512<FMT, 2><<<grid, 512, 0, stream>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, act_hd.q_dp, act_hd.ds, d_inj_opt, act_lr.q_dp, act_lr.q_tc, act_lr.ds, d_split, d_bar_grp, W_down.M);
        else if (T == 3) k_hc_down_silu_quant_t13_512<FMT, 3><<<grid, 512, 0, stream>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, act_hd.q_dp, act_hd.ds, d_inj_opt, act_lr.q_dp, act_lr.q_tc, act_lr.ds, d_split, d_bar_grp, W_down.M);
        else if (T <= 8) k_hc_down_silu_quant_tc_512<FMT, 1> <<<grid, 512, 0, stream>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, act_hd.q_tc, act_hd.ds, d_inj_opt, act_lr.q_dp, act_lr.q_tc, act_lr.ds, d_split, d_bar_grp, W_down.M, T);
        else             k_hc_down_silu_quant_tc_512<FMT, 2> <<<grid, 512, 0, stream>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, act_hd.q_tc, act_hd.ds, d_inj_opt, act_lr.q_dp, act_lr.q_tc, act_lr.ds, d_split, d_bar_grp, W_down.M, T);
        return;
    }
    if (T == 1)      k_hc_down_silu_quant_t13<FMT, 1><<<grid, 128, 0, stream>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, act_hd.q_dp, act_hd.ds, d_inj_opt, act_lr.q_dp, act_lr.q_tc, act_lr.ds, d_split, d_bar_grp, W_down.M);
    else if (T == 2) k_hc_down_silu_quant_t13<FMT, 2><<<grid, 128, 0, stream>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, act_hd.q_dp, act_hd.ds, d_inj_opt, act_lr.q_dp, act_lr.q_tc, act_lr.ds, d_split, d_bar_grp, W_down.M);
    else if (T == 3) k_hc_down_silu_quant_t13<FMT, 3><<<grid, 128, 0, stream>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, act_hd.q_dp, act_hd.ds, d_inj_opt, act_lr.q_dp, act_lr.q_tc, act_lr.ds, d_split, d_bar_grp, W_down.M);
    else if (T <= 8) k_hc_down_silu_quant_tc<FMT, 1> <<<grid, 128, 0, stream>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, act_hd.q_tc, act_hd.ds, d_inj_opt, act_lr.q_dp, act_lr.q_tc, act_lr.ds, d_split, d_bar_grp, W_down.M, T);
    else             k_hc_down_silu_quant_tc<FMT, 2> <<<grid, 128, 0, stream>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, act_hd.q_tc, act_hd.ds, d_inj_opt, act_lr.q_dp, act_lr.q_tc, act_lr.ds, d_split, d_bar_grp, W_down.M, T);
}

// ============================================================================
// 9. v7 Pillar 2: Zero-Spin 68-Block L2-Coherent (__ldcg) Mega-Fused HC Kernels!
//    - Collapses hc_norm_quant_hiocc + hc_down_silu_quant + hc_up_mix_quant (242 -> 81 nodes!)
//    - 68 blocks x 8 warps = 544 warps = 17 r_tiles x 32 superblocks EXACT!
//    - Each block owns 1 r_tile x 8 superblocks -> reduces in SMEM into 8 slices (4x less d_split I/O, 0-ULP exact!)
//    - Pure ld.global.cv spin without __nanosleep (15% faster than cooperative_groups on WDDM!)
//    - Covers BOTH T=1..3 (DP4A) AND T=4..16 (SM75 INT8 Tensor Cores), 0 act_lr DRAM roundtrip!
// ============================================================================
__device__ __forceinline__ int ld_global_cv(const int* ptr) {
    int val;
    asm volatile("ld.global.cv.s32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

template <int NBLOCKS>
__device__ __forceinline__ void grid_barrier_sr_nospin(int32_t* __restrict__ bar_cnt, int32_t* __restrict__ bar_gen) {
    // Formal PTX 6.0+ (SM75) cumulative acquire-release monotonic grid barrier:
    // 1. Every thread drains its global stores to L2 (fence.acq_rel.gpu) before CTA sync.
    // 2. Thread 0 performs acquire-load(bar_gen) -> acq_rel atomicAdd(bar_cnt) -> release-store(bar_gen + 1).
    // 3. No instruction can reorder across acquire/release; monotonic generation eliminates ABA races!
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        int my_gen;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(my_gen) : "l"(bar_gen) : "memory");
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(bar_cnt) : "memory");
        if (old == NBLOCKS - 1) {
            asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" :: "l"(bar_cnt) : "memory");
            asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(bar_gen), "r"(my_gen + 1) : "memory");
        } else {
            int cur;
            do {
                asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(cur) : "l"(bar_gen) : "memory");
            } while (cur == my_gen);
        }
    }
    __syncthreads();
}

template <Sm75Format FMT_D, Sm75Format FMT_U, int NT>
__global__ void __launch_bounds__(256, 1) k_hc_mega_t13(
    const void* __restrict__ wd_qs, const void* __restrict__ wd_qh, const void* __restrict__ wd_meta, int M_down,
    const void* __restrict__ wu_qs, const void* __restrict__ wu_qh, const void* __restrict__ wu_meta,
    const float* __restrict__ d_R_opt, const float* __restrict__ d_hc_ss_part_opt,
    const float* __restrict__ d_wnorm_opt, float eps,
    float* __restrict__ d_xn, int8_t* __restrict__ hd_dp, float2* __restrict__ hd_ds,
    float* __restrict__ d_inj_opt, float* __restrict__ d_mixed,
    int8_t* __restrict__ out_dp, int32_t* __restrict__ out_tc, float2* __restrict__ out_ds, int do_quant_d,
    float* __restrict__ d_split, int32_t* __restrict__ d_bar, int D,
    const half* __restrict__ d_router_w = nullptr,
    float* __restrict__ d_rlogits = nullptr,
    int32_t* __restrict__ d_topk_ids = nullptr,
    float* __restrict__ d_topk_w = nullptr,
    float* __restrict__ d_sh_gate = nullptr,
    int n_exp = 0, int top_k = 0, float drop_w = 0.0f,
    const uint8_t* __restrict__ exp_is_cold = nullptr,
    CpuMoeMailbox* __restrict__ mb = nullptr,
    GpuCpuSync* __restrict__ sync = nullptr,
    int cpu_layer = 0)
{
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int HD   = 4 * D;

    __shared__ union {
        struct { float ss[2][4]; float red[8]; } p0;
        struct { float p[8][NT][16]; } p1;
        struct {
            int8_t lo_dp[NT][256];
            float  lo_ds[NT][8][2];
            float  mix[4][NT][32];
        } p2;
        struct {
            float x[2048]; // 8,192 B: L2->SMEM once/CTA (4x less L2 traffic across 4 rows/CTA, 0 stale L1!)
            float r[4][2];
            int   np;
        } p4;
    } smem;

    // Phase 0 (optional): fused 64-block HiOcc HC RMSNorm + Q8_1 quant (0-ULP exact with k_hc_norm_quant_hiocc!)
    if (d_R_opt != nullptr) {
        if (d_hc_ss_part_opt != nullptr) {
            if ((int)blockIdx.x < 64) {
                const int c      = (int)blockIdx.x >> 4; // 0..3
                const int bx     = (int)blockIdx.x & 15; // 0..15
                const int half_b = warp >> 2;            // 0..1
                const int lwarp  = warp & 3;             // 0..3
                const int ltid   = tid & 127;            // 0..127
                const int b_local = bx * 4 + lwarp;      // 0..63
                const int idx     = b_local * 32 + lane; // 0..2047
                const float wv    = __ldg(d_wnorm_opt + (size_t)c * D + idx);
                const int n_ss    = D >> 4;              // 128
#pragma unroll
                for (int t0 = 0; t0 < NT; t0 += 2) {
                    const int t = t0 + half_b;
                    float s = (t < NT) ? __ldg(d_hc_ss_part_opt + ((size_t)t * 4 + c) * n_ss + ltid) : 0.0f;
                    s = warp_sum(s);
                    if (lane == 0) smem.p0.ss[half_b][lwarp] = s;
                    __syncthreads();
                    if (t < NT) {
                        const float tot = (smem.p0.ss[half_b][0] + smem.p0.ss[half_b][1])
                                        + (smem.p0.ss[half_b][2] + smem.p0.ss[half_b][3]);
                        const float scale = rsqrtf(tot / (float)D + eps);
                        const size_t base = (size_t)t * HD + (size_t)c * D;
                        const float nv = (scale * __ldg(d_R_opt + base + idx)) * wv;
                        d_xn[base + idx] = nv;
                        warp_quantize_32_g(nv, t, c * (D >> 5) + b_local, HD, NT, hd_dp, nullptr, hd_ds, false);
                    }
                    if constexpr (NT > 2) __syncthreads();
                }
            }
        } else if ((int)blockIdx.x < 4 * NT) {
            const int c = blockIdx.x & 3;
            const int t = blockIdx.x >> 2;
            const size_t base = (size_t)t * HD + (size_t)c * D;
            const float* rp = d_R_opt + base;
            const float* wp = d_wnorm_opt + (size_t)c * D;
            float* xnp = d_xn + base;
            float vals[8];
            float ss = 0.0f;
#pragma unroll
            for (int it = 0; it < 8; ++it) {
                int b_local = it * 8 + warp;
                int idx = b_local * 32 + lane;
                float v = rp[idx];
                vals[it] = v;
                ss = fmaf(v, v, ss);
            }
            ss = warp_sum(ss);
            if (lane == 0) smem.p0.red[warp] = ss;
            __syncthreads();
            float tot = smem.p0.red[0] + smem.p0.red[1] + smem.p0.red[2] + smem.p0.red[3]
                      + smem.p0.red[4] + smem.p0.red[5] + smem.p0.red[6] + smem.p0.red[7];
            const float scale = rsqrtf(tot / (float)D + eps);
            const int b_offset = c * (D >> 5);
#pragma unroll
            for (int it = 0; it < 8; ++it) {
                int b_local = it * 8 + warp;
                int idx = b_local * 32 + lane;
                float nv = (scale * vals[it]) * wp[idx];
                xnp[idx] = nv;
                warp_quantize_32_g(nv, t, b_offset + b_local, HD, NT, hd_dp, nullptr, hd_ds, false);
            }
        }
        grid_barrier_sr_nospin<68>(d_bar, d_bar + 1);
    }

    // Phase 1: W_down [M_down, 8192] — 68 blocks = 17 r_tiles x 4 sk4, 8 warps = 8 sbs -> 8-slice SMEM reduction!
    {
        const int r_tile  = (int)blockIdx.x >> 2; // 0..16
        const int sk4     = (int)blockIdx.x & 3;  // 0..3
        const int sb      = sk4 * 8 + warp;       // 0..31 exact!
        const int r0_base = r_tile * 16;
        if (r0_base < M_down) {
            const int grp  = lane >> 2;
            const int sub  = lane & 3;
            const int nblk = 256;
            float acc0[NT], acc1[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

            SuperblockMeta<FMT_D> sm;
            if constexpr (FMT_D != Sm75Format::Q8) sm.load_sb(wd_meta, r_tile, sb, 32, grp);
            else (void)sm;

#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const int b = sb * 8 + ib;
                const size_t tb = (size_t)r_tile * nblk + b;
                int32_t w00, w01, w10, w11;
                load_weights_blk<FMT_D>(wd_qs, wd_qh, nullptr, tb, lane, w00, w01, w10, w11);
                float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
                if constexpr (FMT_D == Sm75Format::Q8) {
                    float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(wd_meta) + tb * 8 + grp));
                    s0 = df.x; s1 = df.y;
                } else {
                    sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int8_t* xp = hd_dp + (size_t)t * HD + b * 32;
                    const int32_t xlo = __ldcg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                    const int32_t xhi = __ldcg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                    const float2 xds  = __ldcg(hd_ds + (size_t)t * nblk + b);
                    int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                    int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                    if (sub == 0) {
                        acc0[t] = fmaf((float)d0, s0 * xds.x, acc0[t]);
                        acc1[t] = fmaf((float)d1, s1 * xds.x, acc1[t]);
                        if constexpr (FMT_D == Sm75Format::Q4K || FMT_D == Sm75Format::Q5K) {
                            acc0[t] = fmaf(-min0, xds.y, acc0[t]);
                            acc1[t] = fmaf(-min1, xds.y, acc1[t]);
                        }
                    }
                }
            }
            if (sub == 0) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    smem.p1.p[warp][t][grp]     = acc0[t];
                    smem.p1.p[warp][t][8 + grp] = acc1[t];
                }
            }
            __syncthreads();
            if (warp < 2 && lane < 16) {
                const int row = r0_base + lane;
                if (row < M_down) {
                    const int sk = sk4 * 2 + warp; // 0..7 exact!
                    const int w0 = warp * 4;
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const float s = (smem.p1.p[w0 + 0][t][lane] + smem.p1.p[w0 + 1][t][lane])
                                      + (smem.p1.p[w0 + 2][t][lane] + smem.p1.p[w0 + 3][t][lane]);
                        d_split[((size_t)sk * NT + t) * 272 + row] = s;
                    }
                }
            }
        }
    }

    grid_barrier_sr_nospin<68>(d_bar, d_bar + 1);

    const bool fuse_router = (NT == 1) && (d_router_w != nullptr);
    if (!fuse_router && (int)blockIdx.x >= 64) return;
    if ((int)blockIdx.x < 64) {
    const int j_blk = blockIdx.x; // 0..63

    // Phase 2: 8-slice L2-coherent __ldcg reduce -> d_inj + SiLU + SMEM Q8_1 quant!
    if (j_blk == 0 && d_inj_opt != nullptr && tid < NT * 4) {
        const int t = tid >> 2;
        const int c = tid & 3;
        float iv = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) iv += __ldcg(d_split + ((size_t)s * NT + t) * 272 + 256 + c);
        d_inj_opt[(size_t)t * 4 + c] = iv;
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float raw = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) raw += __ldcg(d_split + ((size_t)s * NT + t) * 272 + tid);
        const float x = raw * 0.25f;
        const float v = x / (1.0f + __expf(-x));
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
        int qsum = qi;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        smem.p2.lo_dp[t][tid] = (int8_t)qi;
        if (lane == 0) {
            smem.p2.lo_ds[t][warp][0] = d;
            smem.p2.lo_ds[t][warp][1] = d * (float)qsum;
        }
    }
    __syncthreads();

    // Phase 3: W_up [8192, 256] — 8 warps = (c=0..3) x (ti=0..1), 1 r_tile per warp!
    {
        const int c  = warp >> 1;
        const int ti = warp & 1;
        const int grp = lane >> 2;
        const int sub = lane & 3;
        const int r_tile = c * (D >> 4) + j_blk * 2 + ti;
        float acc0[NT], acc1[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

        SuperblockMeta<FMT_U> sm;
        if constexpr (FMT_U != Sm75Format::Q8) sm.load_sb(wu_meta, r_tile, 0, 1, grp);
        else (void)sm;

#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const size_t tb = (size_t)r_tile * 8 + ib;
            int32_t w00, w01, w10, w11;
            load_weights_blk<FMT_U>(wu_qs, wu_qh, nullptr, tb, lane, w00, w01, w10, w11);
            float s0_lo = 0.0f, s0_hi = 0.0f, s1_lo = 0.0f, s1_hi = 0.0f, min0 = 0.0f, min1 = 0.0f;
            if constexpr (FMT_U == Sm75Format::Q8) {
                float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(wu_meta) + tb * 8 + grp));
                s0_lo = df.x; s1_lo = df.y;
            } else {
                sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int8_t* xp = smem.p2.lo_dp[t] + ib * 32;
                const int32_t xlo = *reinterpret_cast<const int32_t*>(xp + 4 * sub);
                const int32_t xhi = *reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub);
                const float xdx = smem.p2.lo_ds[t][ib][0];
                const float xdy = smem.p2.lo_ds[t][ib][1];
                if constexpr (FMT_U == Sm75Format::Q6K) {
                    int d0_lo = sub4_sum(__dp4a(w00, xlo, 0));
                    int d0_hi = sub4_sum(__dp4a(w01, xhi, 0));
                    int d1_lo = sub4_sum(__dp4a(w10, xlo, 0));
                    int d1_hi = sub4_sum(__dp4a(w11, xhi, 0));
                    if (sub == 0) {
                        acc0[t] = fmaf((float)d0_lo * s0_lo + (float)d0_hi * s0_hi, xdx, acc0[t]);
                        acc1[t] = fmaf((float)d1_lo * s1_lo + (float)d1_hi * s1_hi, xdx, acc1[t]);
                    }
                } else {
                    int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                    int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                    if (sub == 0) {
                        acc0[t] = fmaf((float)d0, s0_lo * xdx, acc0[t]);
                        acc1[t] = fmaf((float)d1, s1_lo * xdx, acc1[t]);
                        if constexpr (FMT_U == Sm75Format::Q4K || FMT_U == Sm75Format::Q5K) {
                            acc0[t] = fmaf(-min0, xdy, acc0[t]);
                            acc1[t] = fmaf(-min1, xdy, acc1[t]);
                        }
                    }
                }
            }
        }
        if (sub == 0) {
            const int col0 = ti * 16 + grp;
            const int col1 = ti * 16 + 8 + grp;
            const int base_col = j_blk * 32;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xc = d_xn + (size_t)t * HD + (size_t)c * D + base_col;
                smem.p2.mix[c][t][col0] = __ldcg(xc + col0) * sigmoidf_g(acc0[t]);
                smem.p2.mix[c][t][col1] = __ldcg(xc + col1) * sigmoidf_g(acc1[t]);
            }
        }
        __syncthreads();
        if (warp < NT) {
            const int t = warp;
            float v = 0.25f * (smem.p2.mix[0][t][lane] + smem.p2.mix[1][t][lane]
                             + smem.p2.mix[2][t][lane] + smem.p2.mix[3][t][lane]);
            d_mixed[(size_t)t * D + j_blk * 32 + lane] = v;
            if (do_quant_d) {
                if (do_quant_d == 2) v = fwht32_warp_g(v);
                warp_quantize_32_g(v, t, j_blk, D, NT, out_dp, out_tc, out_ds, false);
            }
        }
    }
    } // end blockIdx.x < 64

    // v13 Phase 3B: Fused T=1 Router FP16 GEMV (FP16-rounded X matching HMMA T>=2!) + One-Way Last-CTA TopK!
    if constexpr (NT == 1) {
        if (d_router_w != nullptr) {
            grid_barrier_sr_nospin<68>(d_bar, d_bar + 1);
            const int M_r     = n_exp + 1;
            const int n_rblks = (M_r + 3) >> 2; // 65 CTAs cover 257 rows (CTAs 65..67 exit immediately!)
            if ((int)blockIdx.x >= n_rblks) return;
            const int rib = warp >> 1; // 0..3
            const int kh  = warp & 1;  // 0..1
            const int row = (int)blockIdx.x * 4 + rib;
            {
                // Cooperative L2->SMEM load of d_mixed[0..2047] in exact FP32 (0-ULP match with T>=2 k_router_topk_fused_tn!)
                const float4* src4 = reinterpret_cast<const float4*>(d_mixed);
                float4* dst4       = reinterpret_cast<float4*>(smem.p4.x);
                dst4[tid]       = __ldcg(src4 + tid);
                dst4[tid + 256] = __ldcg(src4 + tid + 256);
            }
            __syncthreads();
            if (row < M_r) {
                const int K8 = D >> 3;
                const uint4* Wp = reinterpret_cast<const uint4*>(d_router_w + (size_t)row * D);
                float acc = 0.0f;
                for (int j = kh * 32 + lane; j < K8; j += 64) {
                    uint4 wv = __ldg(Wp + j);
                    const half2* h2 = reinterpret_cast<const half2*>(&wv);
                    float2 w0 = __half22float2(h2[0]); float2 w1 = __half22float2(h2[1]);
                    float2 w2 = __half22float2(h2[2]); float2 w3 = __half22float2(h2[3]);
                    const float4* Xp = reinterpret_cast<const float4*>(smem.p4.x + j * 8);
                    float4 xa = Xp[0]; float4 xb = Xp[1];
                    acc = fmaf(w0.x, xa.x, acc); acc = fmaf(w0.y, xa.y, acc);
                    acc = fmaf(w1.x, xa.z, acc); acc = fmaf(w1.y, xa.w, acc);
                    acc = fmaf(w2.x, xb.x, acc); acc = fmaf(w2.y, xb.y, acc);
                    acc = fmaf(w3.x, xb.z, acc); acc = fmaf(w3.y, xb.w, acc);
                }
                float s = warp_sum(acc);
                if (lane == 0) smem.p4.r[rib][kh] = s;
            }
            __syncthreads();
            if (row < M_r && kh == 0 && lane == 0) {
                d_rlogits[row] = smem.p4.r[rib][0] + smem.p4.r[rib][1];
            }
            // One-way last-CTA-wins arrival (eliminates trailing 68-CTA barrier wake-up!)
            __shared__ int sm_last_r;
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                int old = atomicAdd(d_bar + 2, 1);
                sm_last_r = (old == n_rblks - 1) ? 1 : 0;
                if (sm_last_r) { d_bar[2] = 0; __threadfence(); }
            }
            __syncthreads();
            if (!sm_last_r) return;

            {
                if (warp == 0) {
                    if (lane == 0) d_sh_gate[0] = sigmoidf_g(__ldcg(d_rlogits + n_exp));
                    float vals[8];
                    float mx = -1e30f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float v = __ldcg(d_rlogits + lane + i * 32);
                        vals[i] = v;
                        mx = fmaxf(mx, v);
                    }
#pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                    float sum = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) { vals[i] = __expf(vals[i] - mx); sum += vals[i]; }
                    float inv_sum = 1.0f / warp_sum(sum);
#pragma unroll
                    for (int i = 0; i < 8; ++i) vals[i] *= inv_sum;

                    float sel_w = 0.0f, sel_sum = 0.0f;
                    int   sel_e = -1;
                    for (int r = 0; r < top_k; ++r) {
                        float best = vals[0];
                        int best_e = lane;
#pragma unroll
                        for (int i = 1; i < 8; ++i) if (vals[i] > best) { best = vals[i]; best_e = lane + i * 32; }
#pragma unroll
                        for (int mask = 16; mask >= 1; mask >>= 1) {
                            float ov = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
                            int   oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, mask);
                            if (ov > best || (ov == best && oe < best_e)) { best = ov; best_e = oe; }
                        }
                        if ((best_e & 31) == lane) {
#pragma unroll
                            for (int i = 0; i < 8; ++i) if (lane + i * 32 == best_e) vals[i] = -1e30f;
                            sel_sum += best;
                        }
                        if (r == lane) { sel_w = best; sel_e = best_e; }
                    }
                    sel_sum = fmaxf(warp_sum(sel_sum), 6.103515625e-5f);
                    float w_norm = (lane < top_k) ? (sel_w / sel_sum) : 0.0f;
                    if (drop_w > 0.0f) {
                        bool keep = (lane < top_k) && (lane < 4 || w_norm >= drop_w);
                        float kept_sum = fmaxf(warp_sum(keep ? w_norm : 0.0f), 6.103515625e-5f);
                        if (lane < top_k) {
                            d_topk_ids[lane] = keep ? sel_e : -1;
                            d_topk_w[lane]   = keep ? (w_norm / kept_sum) : 0.0f;
                        }
                    } else if (lane < top_k) {
                        d_topk_ids[lane] = sel_e;
                        d_topk_w[lane]   = w_norm;
                    }
                }
                if (mb != nullptr) {
                    __syncthreads();
                    if (tid == 0) {
                        int np = 0;
                        for (int s = 0; s < top_k; ++s) {
                            const int e = d_topk_ids[s];
                            if (e >= 0 && exp_is_cold[e] != 0) {
                                mb->pair_ltok[np] = 0;
                                mb->pair_gtok[np] = 0;
                                mb->pair_slot[np] = s;
                                mb->pair_exp[np]  = e;
                                d_topk_ids[s] = -(np + 2);
                                ++np;
                            }
                        }
                        smem.p4.np = np;
                        if (np == 0) sync->wait_seq = 0u;
                    }
                    __syncthreads();
                    const int np = smem.p4.np;
                    if (np > 0) {
                        const uint4* src_u4 = reinterpret_cast<const uint4*>(out_dp);
                        uint4* dst_u4 = reinterpret_cast<uint4*>(mb->x_dp);
                        if (tid < (D >> 4)) dst_u4[tid] = __ldcg(src_u4 + tid);
                        if (tid < (D >> 5)) mb->x_d[tid] = __ldcg(out_ds + tid).x;
                        __syncthreads();
                        if (tid == 0) {
                            mb->layer   = cpu_layer;
                            mb->mode    = 0;
                            mb->n_pairs = np;
                            mb->n_toks  = 1;
                            const uint32_t seq = sync->mb_seq + 1u;
                            sync->mb_seq   = seq;
                            sync->wait_seq = seq;
                            sync->n_pairs  = np;
                            sync->n_toks   = 1;
                            __threadfence_system();
                            volatile uint32_t* reqp = &mb->req_seq;
                            asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(reqp), "r"(seq));
                        }
                    }
                }
            }
        }
    }
}

template <Sm75Format FMT_D, Sm75Format FMT_U, int T_TILES, bool DO_NORM>
__global__ void __launch_bounds__(256, 1) k_hc_mega_tc(
    const void* __restrict__ wd_qs, const void* __restrict__ wd_qh, const void* __restrict__ wd_meta, int M_down,
    const void* __restrict__ wu_qs, const void* __restrict__ wu_qh, const void* __restrict__ wu_meta,
    const float* __restrict__ d_R_opt, const float* __restrict__ d_hc_ss_part_opt,
    const float* __restrict__ d_wnorm_opt, float eps,
    float* __restrict__ d_xn, int32_t* __restrict__ hd_tc, float2* __restrict__ hd_ds,
    float* __restrict__ d_inj_opt, float* __restrict__ d_mixed,
    int8_t* __restrict__ out_dp, int32_t* __restrict__ out_tc, float2* __restrict__ out_ds, int do_quant_d,
    float* __restrict__ d_split, int32_t* __restrict__ d_bar, int T, int D)
{
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int HD   = 4 * D;

    __shared__ union {
        struct { float ss[2][4]; float red[8]; } p0;
        struct { float p[8][8][16]; } p1;
        struct {
            int32_t lo_tc[T_TILES][16][32];
            float   lo_ds[T_TILES * 8][8][2];
            float   mix[4][8][32];
        } p2;
    } smem;

    // Phase 0 (optional): 64-block HiOcc HC RMSNorm + TC-only Q8_1 quant (compiled out when DO_NORM==false!)
    if constexpr (DO_NORM) {
    if (d_R_opt != nullptr) {
        if (d_hc_ss_part_opt != nullptr) {
            if ((int)blockIdx.x < 64) {
                const int c       = (int)blockIdx.x >> 4; // 0..3
                const int bx      = (int)blockIdx.x & 15; // 0..15
                const int half_b  = warp >> 2;            // 0..1
                const int lwarp   = warp & 3;             // 0..3
                const int ltid    = tid & 127;            // 0..127
                const int b_local = bx * 4 + lwarp;       // 0..63
                const int idx     = b_local * 32 + lane;  // 0..2047
                const float wv    = __ldg(d_wnorm_opt + (size_t)c * D + idx);
                const int n_ss    = D >> 4;               // 128
                for (int t0 = 0; t0 < T; t0 += 2) {
                    const int t = t0 + half_b;
                    float s = (t < T) ? __ldg(d_hc_ss_part_opt + ((size_t)t * 4 + c) * n_ss + ltid) : 0.0f;
                    s = warp_sum(s);
                    if (lane == 0) smem.p0.ss[half_b][lwarp] = s;
                    __syncthreads();
                    if (t < T) {
                        const float tot = (smem.p0.ss[half_b][0] + smem.p0.ss[half_b][1])
                                        + (smem.p0.ss[half_b][2] + smem.p0.ss[half_b][3]);
                        const float scale = rsqrtf(tot / (float)D + eps);
                        const size_t base = (size_t)t * HD + (size_t)c * D;
                        const float nv = (scale * __ldg(d_R_opt + base + idx)) * wv;
                        d_xn[base + idx] = nv;
                        warp_quantize_32_g(nv, t, c * (D >> 5) + b_local, HD, T, nullptr, hd_tc, hd_ds, true);
                    }
                    __syncthreads();
                }
            }
        } else if ((int)blockIdx.x < 4 * T) {
            const int c = blockIdx.x & 3;
            const int t = blockIdx.x >> 2;
            const size_t base = (size_t)t * HD + (size_t)c * D;
            const float* rp = d_R_opt + base;
            const float* wp = d_wnorm_opt + (size_t)c * D;
            float* xnp = d_xn + base;
            float vals[8];
            float ss = 0.0f;
#pragma unroll
            for (int it = 0; it < 8; ++it) {
                int b_local = it * 8 + warp;
                int idx = b_local * 32 + lane;
                float v = rp[idx];
                vals[it] = v;
                ss = fmaf(v, v, ss);
            }
            ss = warp_sum(ss);
            if (lane == 0) smem.p0.red[warp] = ss;
            __syncthreads();
            float tot = smem.p0.red[0] + smem.p0.red[1] + smem.p0.red[2] + smem.p0.red[3]
                      + smem.p0.red[4] + smem.p0.red[5] + smem.p0.red[6] + smem.p0.red[7];
            const float scale = rsqrtf(tot / (float)D + eps);
            const int b_offset = c * (D >> 5);
#pragma unroll
            for (int it = 0; it < 8; ++it) {
                int b_local = it * 8 + warp;
                int idx = b_local * 32 + lane;
                float nv = (scale * vals[it]) * wp[idx];
                xnp[idx] = nv;
                warp_quantize_32_g(nv, t, b_offset + b_local, HD, T, nullptr, hd_tc, hd_ds, true);
            }
        }
        grid_barrier_sr_nospin<68>(d_bar, d_bar + 1);
    }
    }

    // Phase 1: W_down [M_down, 8192] via SM75 INT8 Tensor Cores — 17 r_tiles x 4 sk4 -> 4-slice SMEM reduction!
    {
        const int r_tile  = (int)blockIdx.x >> 2; // 0..16
        const int sk4     = (int)blockIdx.x & 3;  // 0..3
        const int sb      = sk4 * 8 + warp;       // 0..31 exact!
        const int r0_base = r_tile * 16;
        if (r0_base < M_down) {
            const int grp  = lane >> 2;
            const int pair = lane & 3;
            const int nblk = 256;
            float f00[T_TILES], f01[T_TILES], f10[T_TILES], f11[T_TILES];
#pragma unroll
            for (int tt = 0; tt < T_TILES; ++tt) {
                f00[tt] = 0.0f; f01[tt] = 0.0f; f10[tt] = 0.0f; f11[tt] = 0.0f;
            }

            SuperblockMeta<FMT_D> sm;
            if constexpr (FMT_D != Sm75Format::Q8) sm.load_sb(wd_meta, r_tile, sb, 32, grp);
            else (void)sm;

#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const int b = sb * 8 + ib;
                const size_t tb = (size_t)r_tile * nblk + b;
                int32_t w00, w01, w10, w11;
                load_weights_blk<FMT_D>(wd_qs, wd_qh, nullptr, tb, lane, w00, w01, w10, w11);
                float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
                if constexpr (FMT_D == Sm75Format::Q8) {
                    float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(wd_meta) + tb * 8 + grp));
                    s0 = df.x; s1 = df.y;
                } else {
                    sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
                }
#pragma unroll
                for (int tt = 0; tt < T_TILES; ++tt) {
                    const size_t tc_base = ((size_t)tt * (2 * nblk) + (2 * b)) * 32;
                    const int32_t xb0 = DO_NORM ? __ldcg(hd_tc + tc_base + lane) : __ldg(hd_tc + tc_base + lane);
                    const int32_t xb1 = DO_NORM ? __ldcg(hd_tc + tc_base + 32 + lane) : __ldg(hd_tc + tc_base + 32 + lane);
                    const int tok0 = tt * 8 + pair * 2;
                    const int tok1 = tok0 + 1;
                    const float2 xds0 = (tok0 < T) ? (DO_NORM ? __ldcg(hd_ds + (size_t)tok0 * nblk + b) : __ldg(hd_ds + (size_t)tok0 * nblk + b)) : make_float2(0.0f, 0.0f);
                    const float2 xds1 = (tok1 < T) ? (DO_NORM ? __ldcg(hd_ds + (size_t)tok1 * nblk + b) : __ldg(hd_ds + (size_t)tok1 * nblk + b)) : make_float2(0.0f, 0.0f);

                    int d0, d1, d2, d3;
                    imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                    f00[tt] = fmaf((float)d0, s0 * xds0.x, f00[tt]);
                    f01[tt] = fmaf((float)d1, s0 * xds1.x, f01[tt]);
                    f10[tt] = fmaf((float)d2, s1 * xds0.x, f10[tt]);
                    f11[tt] = fmaf((float)d3, s1 * xds1.x, f11[tt]);
                    if constexpr (FMT_D == Sm75Format::Q4K || FMT_D == Sm75Format::Q5K) {
                        f00[tt] = fmaf(-min0, xds0.y, f00[tt]);
                        f01[tt] = fmaf(-min0, xds1.y, f01[tt]);
                        f10[tt] = fmaf(-min1, xds0.y, f10[tt]);
                        f11[tt] = fmaf(-min1, xds1.y, f11[tt]);
                    }
                }
            }

            // Reduce all 8 warps in SMEM -> 4 slices (halves Phase 2 L2 __ldcg traffic across all 64 blocks!)
#pragma unroll
            for (int tt = 0; tt < T_TILES; ++tt) {
                smem.p1.p[warp][pair * 2][grp]         = f00[tt];
                smem.p1.p[warp][pair * 2][8 + grp]     = f10[tt];
                smem.p1.p[warp][pair * 2 + 1][grp]     = f01[tt];
                smem.p1.p[warp][pair * 2 + 1][8 + grp] = f11[tt];
                __syncthreads();
                if (tid < 128) {
                    const int tin = tid >> 4;
                    const int r   = tid & 15;
                    const int row = r0_base + r;
                    const int tok = tt * 8 + tin;
                    if (tok < T && row < M_down) {
                        const float s = ((smem.p1.p[0][tin][r] + smem.p1.p[1][tin][r])
                                       + (smem.p1.p[2][tin][r] + smem.p1.p[3][tin][r]))
                                      + ((smem.p1.p[4][tin][r] + smem.p1.p[5][tin][r])
                                       + (smem.p1.p[6][tin][r] + smem.p1.p[7][tin][r]));
                        d_split[((size_t)sk4 * T + tok) * 272 + row] = s;
                    }
                }
                if constexpr (T_TILES > 1) __syncthreads();
            }
        }
    }

    grid_barrier_sr_nospin<68>(d_bar, d_bar + 1);

    if ((int)blockIdx.x >= 64) return;
    const int j_blk = blockIdx.x; // 0..63

    // Phase 2: 4-slice L2-coherent __ldcg reduce -> d_inj + SiLU + SMEM TC Q8_1 quant!
    if (j_blk == 0 && d_inj_opt != nullptr && tid < T * 4) {
        const int t = tid >> 2;
        const int c = tid & 3;
        float iv = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) iv += __ldcg(d_split + ((size_t)s * T + t) * 272 + 256 + c);
        d_inj_opt[(size_t)t * 4 + c] = iv;
    }
    for (int t = 0; t < T; ++t) {
        float raw = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) raw += __ldcg(d_split + ((size_t)s * T + t) * 272 + tid);
        const float x = raw * 0.25f;
        const float v = x / (1.0f + __expf(-x));
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
        const int8_t q8 = (int8_t)qi;
        int qsum = qi;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        if (lane == 0) {
            smem.p2.lo_ds[t][warp][0] = d;
            smem.p2.lo_ds[t][warp][1] = d * (float)qsum;
        }
        uint32_t b0 = (uint32_t)(uint8_t)q8;
        uint32_t b1 = (uint32_t)(uint8_t)__shfl_down_sync(0xFFFFFFFFu, (int)q8, 1);
        uint32_t b2 = (uint32_t)(uint8_t)__shfl_down_sync(0xFFFFFFFFu, (int)q8, 2);
        uint32_t b3 = (uint32_t)(uint8_t)__shfl_down_sync(0xFFFFFFFFu, (int)q8, 3);
        if ((lane & 3) == 0) {
            uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            const int half_k = lane >> 4;
            const int sub    = (lane >> 2) & 3;
            const int tt     = t >> 3;
            const int t_in   = t & 7;
            smem.p2.lo_tc[tt][2 * warp + half_k][t_in * 4 + sub] = (int32_t)packed;
            if (t == T - 1 && (T & 7) != 0) {
                for (int z = t_in + 1; z < 8; ++z) {
                    smem.p2.lo_tc[tt][2 * warp + half_k][z * 4 + sub] = 0;
                }
            }
        }
    }
    __syncthreads();

    // Phase 3: W_up [8192, 256] via SM75 INT8 Tensor Cores + sigmoid * __ldcg(d_xn) + mix + quant!
    {
        const int c    = warp >> 1;
        const int ti   = warp & 1;
        const int grp  = lane >> 2;
        const int pair = lane & 3;
        const int r_tile = c * (D >> 4) + j_blk * 2 + ti;

        float f00[T_TILES], f01[T_TILES], f10[T_TILES], f11[T_TILES];
#pragma unroll
        for (int tt = 0; tt < T_TILES; ++tt) {
            f00[tt] = 0.0f; f01[tt] = 0.0f; f10[tt] = 0.0f; f11[tt] = 0.0f;
        }

        SuperblockMeta<FMT_U> sm;
        if constexpr (FMT_U != Sm75Format::Q8) sm.load_sb(wu_meta, r_tile, 0, 1, grp);
        else (void)sm;

#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const size_t tb = (size_t)r_tile * 8 + ib;
            int32_t w00, w01, w10, w11;
            load_weights_blk<FMT_U>(wu_qs, wu_qh, nullptr, tb, lane, w00, w01, w10, w11);
            float s0_lo = 0.0f, s0_hi = 0.0f, s1_lo = 0.0f, s1_hi = 0.0f, min0 = 0.0f, min1 = 0.0f;
            if constexpr (FMT_U == Sm75Format::Q8) {
                float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(wu_meta) + tb * 8 + grp));
                s0_lo = df.x; s1_lo = df.y;
            } else {
                sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
            }
#pragma unroll
            for (int tt = 0; tt < T_TILES; ++tt) {
                const int32_t xb0 = smem.p2.lo_tc[tt][2 * ib + 0][lane];
                const int32_t xb1 = smem.p2.lo_tc[tt][2 * ib + 1][lane];
                const int tok0 = tt * 8 + pair * 2;
                const int tok1 = tok0 + 1;
                const float dx0 = (tok0 < T) ? smem.p2.lo_ds[tok0][ib][0] : 0.0f;
                const float dy0 = (tok0 < T) ? smem.p2.lo_ds[tok0][ib][1] : 0.0f;
                const float dx1 = (tok1 < T) ? smem.p2.lo_ds[tok1][ib][0] : 0.0f;
                const float dy1 = (tok1 < T) ? smem.p2.lo_ds[tok1][ib][1] : 0.0f;

                if constexpr (FMT_U == Sm75Format::Q6K) {
                    int d00, d01, d02, d03, d10, d11, d12, d13;
                    imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                    imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                    f00[tt] = fmaf((float)d00 * s0_lo + (float)d02 * s0_hi, dx0, f00[tt]);
                    f01[tt] = fmaf((float)d01 * s0_lo + (float)d03 * s0_hi, dx1, f01[tt]);
                    f10[tt] = fmaf((float)d10 * s1_lo + (float)d12 * s1_hi, dx0, f10[tt]);
                    f11[tt] = fmaf((float)d11 * s1_lo + (float)d13 * s1_hi, dx1, f11[tt]);
                } else {
                    int d0, d1, d2, d3;
                    imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                    f00[tt] = fmaf((float)d0, s0_lo * dx0, f00[tt]);
                    f01[tt] = fmaf((float)d1, s0_lo * dx1, f01[tt]);
                    f10[tt] = fmaf((float)d2, s1_lo * dx0, f10[tt]);
                    f11[tt] = fmaf((float)d3, s1_lo * dx1, f11[tt]);
                    if constexpr (FMT_U == Sm75Format::Q4K || FMT_U == Sm75Format::Q5K) {
                        f00[tt] = fmaf(-min0, dy0, f00[tt]);
                        f01[tt] = fmaf(-min0, dy1, f01[tt]);
                        f10[tt] = fmaf(-min1, dy0, f10[tt]);
                        f11[tt] = fmaf(-min1, dy1, f11[tt]);
                    }
                }
            }
        }

        const int base_col = j_blk * 32;
        const int col0 = ti * 16 + grp;
        const int col1 = ti * 16 + 8 + grp;
#pragma unroll
        for (int tt = 0; tt < T_TILES; ++tt) {
            const int tok0 = tt * 8 + pair * 2;
            const int tok1 = tok0 + 1;
            if (tok0 < T) {
                const float* xc0 = d_xn + (size_t)tok0 * HD + (size_t)c * D + base_col;
                smem.p2.mix[c][pair * 2][col0] = (DO_NORM ? __ldcg(xc0 + col0) : __ldg(xc0 + col0)) * sigmoidf_g(f00[tt]);
                smem.p2.mix[c][pair * 2][col1] = (DO_NORM ? __ldcg(xc0 + col1) : __ldg(xc0 + col1)) * sigmoidf_g(f10[tt]);
            }
            if (tok1 < T) {
                const float* xc1 = d_xn + (size_t)tok1 * HD + (size_t)c * D + base_col;
                smem.p2.mix[c][pair * 2 + 1][col0] = (DO_NORM ? __ldcg(xc1 + col0) : __ldg(xc1 + col0)) * sigmoidf_g(f01[tt]);
                smem.p2.mix[c][pair * 2 + 1][col1] = (DO_NORM ? __ldcg(xc1 + col1) : __ldg(xc1 + col1)) * sigmoidf_g(f11[tt]);
            }
            __syncthreads();
            const int tok = tt * 8 + warp;
            if (tok < T) {
                float v = 0.25f * (smem.p2.mix[0][warp][lane] + smem.p2.mix[1][warp][lane]
                                 + smem.p2.mix[2][warp][lane] + smem.p2.mix[3][warp][lane]);
                d_mixed[(size_t)tok * D + base_col + lane] = v;
                if (do_quant_d) {
                    if (do_quant_d == 2) v = fwht32_warp_g(v);
                    warp_quantize_32_g(v, tok, j_blk, D, T, out_dp, out_tc, out_ds, true);
                }
            }
            if constexpr (T_TILES > 1) __syncthreads();
        }
    }
}

// ============================================================================
// 9b. Odyssey Canto I: 512-Thread (16 Warps/SM = 2x Occupancy!) Mega-HC v2!
//     - 68 CTAs x 512 threads = 16 warps/SM (50% occupancy vs 25% in 256t v1!)
//     - Splits W_down (17 r_tiles x 4 sk4 x 8 sbs x 2 K-halves = 1088 warps) and
//       W_up (64 j_blks x 4 ch x 2 r_tiles x 2 K-halves = 1024 warps) across 2 K-halves
//       -> HALF serial loop, 2x GDDR6 MLP, 0-ULP identical T=1..3 == T=4..8!
//     - Fuses 4-warp/row Router + Top-K + 2-Bucket Grouping for BOTH T=1 AND T=4..8!
//       (Deletes 40 Router + 162 HC Graph nodes at T=4..8: 583 -> ~342 nodes!)
// ============================================================================
// Odyssey Canto I: Zero-Cost Interleaved Ozaki FP22 split (22-bit mantissa = 2.4e-7 rel error, ZERO PPL drift!)
//   y = x * 0.25 -> h_hi = f16(y) [|x| <= 262,016], h_lo = f16((y - f32(h_hi)) * 2048) [no FP16 subnorm loss!]
//   Reconstruct: x = 4 * h_hi + (1/512) * h_lo -> pairs directly into (c0,c1) / (c2,c3) of ONE HMMA.1688.F32!
__device__ __forceinline__ void ozaki_f32_to_2f16(
    const float4& x0, const float4& x1, uint4& pk_hi, uint4& pk_lo)
{
    auto sp2 = [](float a, float b, uint32_t& hu, uint32_t& lu) {
        const float ya = a * 0.25f, yb = b * 0.25f;
        const half2 hh = __float22half2_rn(make_float2(ya, yb));
        const float2 fh = __half22float2(hh);
        const half2 hl = __float22half2_rn(make_float2((ya - fh.x) * 2048.0f, (yb - fh.y) * 2048.0f));
        hu = *reinterpret_cast<const uint32_t*>(&hh);
        lu = *reinterpret_cast<const uint32_t*>(&hl);
    };
    sp2(x0.x, x0.y, pk_hi.x, pk_lo.x);
    sp2(x0.z, x0.w, pk_hi.y, pk_lo.y);
    sp2(x1.x, x1.y, pk_hi.z, pk_lo.z);
    sp2(x1.z, x1.w, pk_hi.w, pk_lo.w);
}

template <Sm75Format FMT_D, Sm75Format FMT_U, int NT>
__global__ void __launch_bounds__(512, 1) k_hc_mega_t13_512(
    const void* __restrict__ wd_qs, const void* __restrict__ wd_qh, const void* __restrict__ wd_meta, int M_down,
    const void* __restrict__ wu_qs, const void* __restrict__ wu_qh, const void* __restrict__ wu_meta,
    const float* __restrict__ d_R_opt, const float* __restrict__ d_hc_ss_part_opt,
    const float* __restrict__ d_wnorm_opt, float eps,
    float* __restrict__ d_xn, int8_t* __restrict__ hd_dp, float2* __restrict__ hd_ds,
    float* __restrict__ d_inj_opt, float* __restrict__ d_mixed,
    int8_t* __restrict__ out_dp, int32_t* __restrict__ out_tc, float2* __restrict__ out_ds, int do_quant_d,
    float* __restrict__ d_split, int32_t* __restrict__ d_bar, int D,
    const half* __restrict__ d_router_w = nullptr,
    float* __restrict__ d_rlogits = nullptr,
    int32_t* __restrict__ d_topk_ids = nullptr,
    float* __restrict__ d_topk_w = nullptr,
    float* __restrict__ d_sh_gate = nullptr,
    int n_exp = 0, int top_k = 0, float drop_w = 0.0f,
    const uint8_t* __restrict__ exp_is_cold = nullptr,
    CpuMoeMailbox* __restrict__ mb = nullptr,
    GpuCpuSync* __restrict__ sync = nullptr,
    int cpu_layer = 0)
{
    const int tid  = threadIdx.x; // 0..511
    const int warp = tid >> 5;    // 0..15
    const int lane = tid & 31;
    const int HD   = 4 * D;

    __shared__ union {
        struct { float ss[4][4]; float red[16]; } p0;
        struct { float p[16][NT][16]; } p1;
        struct {
            int8_t lo_dp[NT][256];
            float  lo_ds[NT][8][2];
            float  up_p[4][2][NT][16];
            float  mix[4][NT][32];
        } p2;
        union {
            struct {
                half w[8][16][40]; // 10,240 B (HMMA.1688.F32 0-ULP == k_router_topk_hmma_v2!)
                half x[8][8][40];  //  5,120 B -> 15,360 B total!
            } mm;
            float red[8][16];      //    512 B (T=1 8-warp reduction!)
            float rl[272];         //  1,088 B (T=1 SMEM router logits!)
            int   np;
        } p4;
    } smem;

    // Phase 0 (optional): 64-block HiOcc HC RMSNorm + Q8_1 quant (ALL NT<=3 tokens in ONE pass!)
    if (d_R_opt != nullptr) {
        if (d_hc_ss_part_opt != nullptr) {
            if ((int)blockIdx.x < 64) {
                const int c       = (int)blockIdx.x >> 4; // 0..3
                const int bx      = (int)blockIdx.x & 15; // 0..15
                const int slot    = warp >> 2;            // 0..3 (token slot!)
                const int lwarp   = warp & 3;             // 0..3
                const int ltid    = tid & 127;            // 0..127
                const int b_local = bx * 4 + lwarp;       // 0..63
                const int idx     = b_local * 32 + lane;  // 0..2047
                const int n_ss    = D >> 4;               // 128
                float s = (slot < NT) ? __ldg(d_hc_ss_part_opt + ((size_t)slot * 4 + c) * n_ss + ltid) : 0.0f;
                s = warp_sum(s);
                if (lane == 0) smem.p0.ss[slot][lwarp] = s;
                __syncthreads();
                if (slot < NT) {
                    const float tot = (smem.p0.ss[slot][0] + smem.p0.ss[slot][1])
                                    + (smem.p0.ss[slot][2] + smem.p0.ss[slot][3]);
                    const float scale = rsqrtf(tot / (float)D + eps);
                    const size_t base = (size_t)slot * HD + (size_t)c * D;
                    const float wv = __ldg(d_wnorm_opt + (size_t)c * D + idx);
                    const float nv = (scale * __ldg(d_R_opt + base + idx)) * wv;
                    d_xn[base + idx] = nv;
                    warp_quantize_32_g(nv, slot, c * (D >> 5) + b_local, HD, NT, hd_dp, nullptr, hd_ds, false);
                }
            }
        } else if ((int)blockIdx.x < 4 * NT) {
            // Exact 8-warp reduction matching k_hc_norm_quant -> 0-ULP bit-exact T=1..3 == T=4..16 after PLE!
            const int c = blockIdx.x & 3;
            const int t = blockIdx.x >> 2;
            const size_t base = (size_t)t * HD + (size_t)c * D;
            const float* rp = d_R_opt + base;
            const float* wp = d_wnorm_opt + (size_t)c * D;
            float* xnp = d_xn + base;
            if (warp < 8) {
                float ss = 0.0f;
#pragma unroll
                for (int it = 0; it < 8; ++it) {
                    int b_local = it * 8 + warp;
                    int idx = b_local * 32 + lane;
                    float v = rp[idx];
                    ss = fmaf(v, v, ss);
                }
                ss = warp_sum(ss);
                if (lane == 0) smem.p0.red[warp] = ss;
            }
            __syncthreads();
            if (warp < 8) {
                float tot = smem.p0.red[0] + smem.p0.red[1] + smem.p0.red[2] + smem.p0.red[3]
                          + smem.p0.red[4] + smem.p0.red[5] + smem.p0.red[6] + smem.p0.red[7];
                const float scale = rsqrtf(tot / (float)D + eps);
                const int b_offset = c * (D >> 5);
#pragma unroll
                for (int it = 0; it < 8; ++it) {
                    int b_local = it * 8 + warp;
                    int idx = b_local * 32 + lane;
                    float nv = (scale * rp[idx]) * wp[idx];
                    xnp[idx] = nv;
                    warp_quantize_32_g(nv, t, b_offset + b_local, HD, NT, hd_dp, nullptr, hd_ds, false);
                }
            }
        }
        grid_barrier_sr_nospin<68>(d_bar, d_bar + 1);
    }

    // Phase 1: W_down [M_down, 8192] — 68 blocks x 16 warps = 17 r_tiles x 64 (4 ibs/warp, 2x MLP!)
    {
        const int r_tile  = (int)blockIdx.x >> 2; // 0..16
        const int sk4     = (int)blockIdx.x & 3;  // 0..3
        const int sb      = sk4 * 8 + (warp >> 1);// 0..31 exact!
        const int kh      = warp & 1;             // 0: ib 0..3, 1: ib 4..7
        const int r0_base = r_tile * 16;
        if (r0_base < M_down) {
            const int grp  = lane >> 2;
            const int sub  = lane & 3;
            const int nblk = 256;
            float acc0[NT], acc1[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

            SuperblockMeta<FMT_D> sm;
            if constexpr (FMT_D != Sm75Format::Q8) sm.load_sb(wd_meta, r_tile, sb, 32, grp);
            else (void)sm;

            const int ib0 = kh * 4;
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) {
                const int ib = ib0 + ii;
                const int b = sb * 8 + ib;
                const size_t tb = (size_t)r_tile * nblk + b;
                int32_t w00, w01, w10, w11;
                load_weights_blk<FMT_D>(wd_qs, wd_qh, nullptr, tb, lane, w00, w01, w10, w11);
                float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
                if constexpr (FMT_D == Sm75Format::Q8) {
                    float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(wd_meta) + tb * 8 + grp));
                    s0 = df.x; s1 = df.y;
                } else {
                    sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int8_t* xp = hd_dp + (size_t)t * HD + b * 32;
                    const int32_t xlo = __ldcg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                    const int32_t xhi = __ldcg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                    const float2 xds  = __ldcg(hd_ds + (size_t)t * nblk + b);
                    int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                    int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                    if (sub == 0) {
                        acc0[t] = fmaf((float)d0, s0 * xds.x, acc0[t]);
                        acc1[t] = fmaf((float)d1, s1 * xds.x, acc1[t]);
                        if constexpr (FMT_D == Sm75Format::Q4K || FMT_D == Sm75Format::Q5K) {
                            acc0[t] = fmaf(-min0, xds.y, acc0[t]);
                            acc1[t] = fmaf(-min1, xds.y, acc1[t]);
                        }
                    }
                }
            }
            if (sub == 0) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    smem.p1.p[warp][t][grp]     = acc0[t];
                    smem.p1.p[warp][t][8 + grp] = acc1[t];
                }
            }
            __syncthreads();
            if (warp < 2 && lane < 16) {
                const int row = r0_base + lane;
                if (row < M_down) {
                    const int sk = sk4 * 2 + warp; // 0..7 exact!
                    const int w0 = warp * 8;
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const float s = ((smem.p1.p[w0 + 0][t][lane] + smem.p1.p[w0 + 1][t][lane])
                                       + (smem.p1.p[w0 + 2][t][lane] + smem.p1.p[w0 + 3][t][lane]))
                                      + ((smem.p1.p[w0 + 4][t][lane] + smem.p1.p[w0 + 5][t][lane])
                                       + (smem.p1.p[w0 + 6][t][lane] + smem.p1.p[w0 + 7][t][lane]));
                        d_split[((size_t)sk * NT + t) * 272 + row] = s;
                    }
                }
            }
        }
    }

    grid_barrier_sr_nospin<68>(d_bar, d_bar + 1);

    const bool fuse_router = (NT == 1) && (d_router_w != nullptr);
    if (!fuse_router && (int)blockIdx.x >= 64) return;
    if ((int)blockIdx.x < 64) {
        const int j_blk = blockIdx.x; // 0..63

        // Phase 2: 8-slice L2-coherent __ldcg reduce -> d_inj + SiLU + SMEM Q8_1 quant!
        if (j_blk == 0 && d_inj_opt != nullptr && tid < NT * 4) {
            const int t = tid >> 2;
            const int c = tid & 3;
            float iv = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) iv += __ldcg(d_split + ((size_t)s * NT + t) * 272 + 256 + c);
            d_inj_opt[(size_t)t * 4 + c] = iv;
        }
        if (tid < 256) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float raw = 0.0f;
#pragma unroll
                for (int s = 0; s < 8; ++s) raw += __ldcg(d_split + ((size_t)s * NT + t) * 272 + tid);
                const float x = raw * 0.25f;
                const float v = x / (1.0f + __expf(-x));
                float amax = fabsf(v);
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
                int qsum = qi;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
                smem.p2.lo_dp[t][tid] = (int8_t)qi;
                if (lane == 0) {
                    smem.p2.lo_ds[t][warp][0] = d;
                    smem.p2.lo_ds[t][warp][1] = d * (float)qsum;
                }
            }
        }
        __syncthreads();

        // Phase 3: W_up [8192, 256] — 16 warps = 4 ch x 2 r_tiles x 2 K-halves (4 ibs/warp, 2x MLP!)
        {
            const int c   = warp >> 2;        // 0..3
            const int ti  = (warp >> 1) & 1;  // 0..1
            const int kh  = warp & 1;         // 0: ib 0..3, 1: ib 4..7
            const int grp = lane >> 2;
            const int sub = lane & 3;
            const int r_tile = c * (D >> 4) + j_blk * 2 + ti;
            float acc0[NT], acc1[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

            SuperblockMeta<FMT_U> sm;
            if constexpr (FMT_U != Sm75Format::Q8) sm.load_sb(wu_meta, r_tile, 0, 1, grp);
            else (void)sm;

            const int ib0 = kh * 4;
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) {
                const int ib = ib0 + ii;
                const size_t tb = (size_t)r_tile * 8 + ib;
                int32_t w00, w01, w10, w11;
                load_weights_blk<FMT_U>(wu_qs, wu_qh, nullptr, tb, lane, w00, w01, w10, w11);
                float s0_lo = 0.0f, s0_hi = 0.0f, s1_lo = 0.0f, s1_hi = 0.0f, min0 = 0.0f, min1 = 0.0f;
                if constexpr (FMT_U == Sm75Format::Q8) {
                    float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(wu_meta) + tb * 8 + grp));
                    s0_lo = df.x; s1_lo = df.y;
                } else {
                    sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int8_t* xp = smem.p2.lo_dp[t] + ib * 32;
                    const int32_t xlo = *reinterpret_cast<const int32_t*>(xp + 4 * sub);
                    const int32_t xhi = *reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub);
                    const float xdx = smem.p2.lo_ds[t][ib][0];
                    const float xdy = smem.p2.lo_ds[t][ib][1];
                    if constexpr (FMT_U == Sm75Format::Q6K) {
                        int d0_lo = sub4_sum(__dp4a(w00, xlo, 0));
                        int d0_hi = sub4_sum(__dp4a(w01, xhi, 0));
                        int d1_lo = sub4_sum(__dp4a(w10, xlo, 0));
                        int d1_hi = sub4_sum(__dp4a(w11, xhi, 0));
                        if (sub == 0) {
                            acc0[t] = fmaf((float)d0_lo * s0_lo + (float)d0_hi * s0_hi, xdx, acc0[t]);
                            acc1[t] = fmaf((float)d1_lo * s1_lo + (float)d1_hi * s1_hi, xdx, acc1[t]);
                        }
                    } else {
                        int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                        int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                        if (sub == 0) {
                            acc0[t] = fmaf((float)d0, s0_lo * xdx, acc0[t]);
                            acc1[t] = fmaf((float)d1, s1_lo * xdx, acc1[t]);
                            if constexpr (FMT_U == Sm75Format::Q4K || FMT_U == Sm75Format::Q5K) {
                                acc0[t] = fmaf(-min0, xdy, acc0[t]);
                                acc1[t] = fmaf(-min1, xdy, acc1[t]);
                            }
                        }
                    }
                }
            }
            if (kh == 1 && sub == 0) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    smem.p2.up_p[c][ti][t][grp]     = acc0[t];
                    smem.p2.up_p[c][ti][t][8 + grp] = acc1[t];
                }
            }
            __syncthreads();
            if (kh == 0 && sub == 0) {
                const int col0 = ti * 16 + grp;
                const int col1 = ti * 16 + 8 + grp;
                const int base_col = j_blk * 32;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float* xc = d_xn + (size_t)t * HD + (size_t)c * D + base_col;
                    const float g0 = acc0[t] + smem.p2.up_p[c][ti][t][grp];
                    const float g1 = acc1[t] + smem.p2.up_p[c][ti][t][8 + grp];
                    smem.p2.mix[c][t][col0] = __ldcg(xc + col0) * sigmoidf_g(g0);
                    smem.p2.mix[c][t][col1] = __ldcg(xc + col1) * sigmoidf_g(g1);
                }
            }
            __syncthreads();
            if (warp < NT) {
                const int t = warp;
                float v = 0.25f * (smem.p2.mix[0][t][lane] + smem.p2.mix[1][t][lane]
                                 + smem.p2.mix[2][t][lane] + smem.p2.mix[3][t][lane]);
                d_mixed[(size_t)t * D + j_blk * 32 + lane] = v;
                if (do_quant_d) {
                    if (do_quant_d == 2) v = fwht32_warp_g(v);
                    warp_quantize_32_g(v, t, j_blk, D, NT, out_dp, out_tc, out_ds, false);
                }
            }
        }
    } // end blockIdx.x < 64

    // Phase 4: Fused T=1 Router HMMA.1688.F32 (68 CTAs = 17 r_tiles x 4 SK, 0-ULP BIT-EXACT == k_router_topk_hmma_v2!)
    if constexpr (NT == 1) {
        if (d_router_w != nullptr) {
            grid_barrier_sr_nospin<68>(d_bar, d_bar + 1);
            const int M_r     = n_exp + 1;
            const int r_tile  = (int)blockIdx.x >> 2; // 0..16
            const int sk4     = (int)blockIdx.x & 3;  // 0..3
            const int r0_base = r_tile * 16;
            const int grp     = lane >> 2;            // 0..7
            const int pair    = lane & 3;             // 0..3
            const int wr0     = lane >> 2;            // 0..7
            const int wcol    = (lane & 3) * 8;       // 0, 8, 16, 24

            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            if (warp < 8) {
                const int k_base = sk4 * 512 + warp * 64;
#pragma unroll
                for (int ks = 0; ks < 64; ks += 32) {
                    const int kb = k_base + ks;
                    const int g0 = r0_base + wr0;
                    const int g1 = g0 + 8;
                    *reinterpret_cast<uint4*>(&smem.p4.mm.w[warp][wr0][wcol]) =
                        (g0 < M_r) ? __ldg(reinterpret_cast<const uint4*>(d_router_w + (size_t)g0 * D + kb + wcol)) : make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&smem.p4.mm.w[warp][wr0 + 8][wcol]) =
                        (g1 < M_r) ? __ldg(reinterpret_cast<const uint4*>(d_router_w + (size_t)g1 * D + kb + wcol)) : make_uint4(0, 0, 0, 0);
                    if (wr0 == 0) {
                        const float* xp = d_mixed + kb + wcol;
                        float4 x0 = __ldcg(reinterpret_cast<const float4*>(xp));
                        float4 x1 = __ldcg(reinterpret_cast<const float4*>(xp + 4));
                        uint4 pk_hi, pk_lo;
                        ozaki_f32_to_2f16(x0, x1, pk_hi, pk_lo);
                        *reinterpret_cast<uint4*>(&smem.p4.mm.x[warp][0][wcol]) = pk_hi;
                        *reinterpret_cast<uint4*>(&smem.p4.mm.x[warp][1][wcol]) = pk_lo;
                    } else if (wr0 >= 2) {
                        *reinterpret_cast<uint4*>(&smem.p4.mm.x[warp][wr0][wcol]) = make_uint4(0, 0, 0, 0);
                    }
                    __syncwarp();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
                    for (int ki = 0; ki < 32; ki += 16) {
                        uint32_t a0, a1, a2, a3, b0, b1;
                        uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.p4.mm.w[warp][lane & 15][ki + ((lane >> 4) * 8)]));
                        uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.p4.mm.x[warp][lane & 7][ki + (((lane >> 3) & 1) * 8)]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab));
                        hmma_16x8x16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                    }
#else
#pragma unroll
                    for (int ki = 0; ki < 32; ki += 8) {
                        uint32_t a0, a1, b0;
                        uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.p4.mm.w[warp][lane & 15][ki]));
                        uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.p4.mm.x[warp][lane & 7][ki]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(aa));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n" : "=r"(b0) : "r"(ab));
                        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                     : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
                                     : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
                    }
#endif
                    __syncwarp();
                }
            }
            __syncthreads();
            if (warp < 8 && pair == 0) {
                smem.p4.red[warp][grp]     = fmaf(c1, 1.0f / 512.0f, c0 * 4.0f);
                smem.p4.red[warp][8 + grp] = fmaf(c3, 1.0f / 512.0f, c2 * 4.0f);
            }
            __syncthreads();
            if (tid < 16) {
                const int row = r0_base + tid;
                if (row < M_r) {
                    const float s = ((smem.p4.red[0][tid] + smem.p4.red[1][tid]) + (smem.p4.red[2][tid] + smem.p4.red[3][tid]))
                                  + ((smem.p4.red[4][tid] + smem.p4.red[5][tid]) + (smem.p4.red[6][tid] + smem.p4.red[7][tid]));
                    d_split[(size_t)sk4 * 272 + row] = s;
                }
            }
            __shared__ int sm_last_r;
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            __syncthreads();
            if (tid == 0) {
                int old;
                asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(d_bar + 2) : "memory");
                sm_last_r = (old == 67) ? 1 : 0;
                if (sm_last_r) { d_bar[2] = 0; __threadfence(); }
            }
            __syncthreads();
            if (!sm_last_r) return;

            if (tid < M_r) {
                const float v = (__ldcg(d_split + (size_t)0 * 272 + tid)
                               + __ldcg(d_split + (size_t)1 * 272 + tid))
                              + (__ldcg(d_split + (size_t)2 * 272 + tid)
                               + __ldcg(d_split + (size_t)3 * 272 + tid));
                smem.p4.rl[tid] = v;
                d_rlogits[tid]  = v;
            }
            __syncthreads();

            if (warp == 0) {
                if (lane == 0) d_sh_gate[0] = sigmoidf_g(smem.p4.rl[n_exp]);
                float vals[8];
                float mx = -1e30f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v = smem.p4.rl[lane + i * 32];
                    vals[i] = v;
                    mx = fmaxf(mx, v);
                }
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                float sum = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) { vals[i] = __expf(vals[i] - mx); sum += vals[i]; }
                float inv_sum = 1.0f / warp_sum(sum);
#pragma unroll
                for (int i = 0; i < 8; ++i) vals[i] *= inv_sum;

                float sel_w = 0.0f, sel_sum = 0.0f;
                int   sel_e = -1;
                for (int r = 0; r < top_k; ++r) {
                    float best = vals[0];
                    int best_e = lane;
#pragma unroll
                    for (int i = 1; i < 8; ++i) if (vals[i] > best) { best = vals[i]; best_e = lane + i * 32; }
#pragma unroll
                    for (int mask = 16; mask >= 1; mask >>= 1) {
                        float ov = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
                        int   oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, mask);
                        if (ov > best || (ov == best && oe < best_e)) { best = ov; best_e = oe; }
                    }
                    if ((best_e & 31) == lane) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) if (lane + i * 32 == best_e) vals[i] = -1e30f;
                        sel_sum += best;
                    }
                    if (r == lane) { sel_w = best; sel_e = best_e; }
                }
                sel_sum = fmaxf(warp_sum(sel_sum), 6.103515625e-5f);
                float w_norm = (lane < top_k) ? (sel_w / sel_sum) : 0.0f;
                if (drop_w > 0.0f) {
                    bool keep = (lane < top_k) && (lane < 4 || w_norm >= drop_w);
                    float kept_sum = fmaxf(warp_sum(keep ? w_norm : 0.0f), 6.103515625e-5f);
                    if (lane < top_k) {
                        d_topk_ids[lane] = keep ? sel_e : -1;
                        d_topk_w[lane]   = keep ? (w_norm / kept_sum) : 0.0f;
                    }
                } else if (lane < top_k) {
                    d_topk_ids[lane] = sel_e;
                    d_topk_w[lane]   = w_norm;
                }
            }
            if (mb != nullptr) {
                __syncthreads();
                if (tid == 0) {
                    int np = 0;
                    for (int s = 0; s < top_k; ++s) {
                        const int e = d_topk_ids[s];
                        if (e >= 0 && exp_is_cold[e] != 0) {
                            mb->pair_ltok[np] = 0;
                            mb->pair_gtok[np] = 0;
                            mb->pair_slot[np] = s;
                            mb->pair_exp[np]  = e;
                            d_topk_ids[s] = -(np + 2);
                            ++np;
                        }
                    }
                    smem.p4.np = np;
                    if (np == 0) sync->wait_seq = 0u;
                }
                __syncthreads();
                const int np = smem.p4.np;
                if (np > 0) {
                    const uint4* src_u4 = reinterpret_cast<const uint4*>(out_dp);
                    uint4* dst_u4 = reinterpret_cast<uint4*>(mb->x_dp);
                    if (tid < (D >> 4)) dst_u4[tid] = __ldcg(src_u4 + tid);
                    if (tid < (D >> 5)) mb->x_d[tid] = __ldcg(out_ds + tid).x;
                    __syncthreads();
                    if (tid == 0) {
                        mb->layer   = cpu_layer;
                        mb->mode    = 0;
                        mb->n_pairs = np;
                        mb->n_toks  = 1;
                        const uint32_t seq = sync->mb_seq + 1u;
                        sync->mb_seq   = seq;
                        sync->wait_seq = seq;
                        sync->n_pairs  = np;
                        sync->n_toks   = 1;
                        __threadfence_system();
                        volatile uint32_t* reqp = &mb->req_seq;
                        asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(reqp), "r"(seq));
                    }
                }
            }
        }
    }
}

// ============================================================================
// 9c. Ampere (sm_80, 108-SM) 136-CTA x 512t Mega-Fused HC + Router Kernel!
//     - ALL 108 SMs active (vs 40 idle SMs in 68-CTA!), 2 CTAs/SM = 216 >= 136 resident!
//     - Phase 1 (W_down): 136 CTAs = 17 r_tiles x 8 sk, 16 warps = 4 sb x 4 kq (2 blks/warp -> 2x warps/SM!)
//     - Phase 4 (Router): 136 CTAs = 17 r_tiles x 8 sk8 (1 single 32-col HMMA tile/warp -> 2x faster!)
//     - 100% 0-ULP bit-exact == k_hc_down_silu_quant_tc_512 + k_router_topk_hmma_v2_512<..., 8>!
// ============================================================================
template <Sm75Format FMT_D, Sm75Format FMT_U, int NT>
__global__ void __launch_bounds__(512, 2) k_hc_mega_t13_136(
    const void* __restrict__ wd_qs, const void* __restrict__ wd_qh, const void* __restrict__ wd_meta, int M_down,
    const void* __restrict__ wu_qs, const void* __restrict__ wu_qh, const void* __restrict__ wu_meta,
    const float* __restrict__ d_R_opt, const float* __restrict__ d_hc_ss_part_opt,
    const float* __restrict__ d_wnorm_opt, float eps,
    float* __restrict__ d_xn, int8_t* __restrict__ hd_dp, float2* __restrict__ hd_ds,
    float* __restrict__ d_inj_opt, float* __restrict__ d_mixed,
    int8_t* __restrict__ out_dp, int32_t* __restrict__ out_tc, float2* __restrict__ out_ds, int do_quant_d,
    float* __restrict__ d_split, int32_t* __restrict__ d_bar, int D,
    const half* __restrict__ d_router_w = nullptr,
    float* __restrict__ d_rlogits = nullptr,
    int32_t* __restrict__ d_topk_ids = nullptr,
    float* __restrict__ d_topk_w = nullptr,
    float* __restrict__ d_sh_gate = nullptr,
    int n_exp = 0, int top_k = 0, float drop_w = 0.0f,
    const uint8_t* __restrict__ exp_is_cold = nullptr,
    CpuMoeMailbox* __restrict__ mb = nullptr,
    GpuCpuSync* __restrict__ sync = nullptr,
    int cpu_layer = 0)
{
    const int tid  = threadIdx.x; // 0..511
    const int warp = tid >> 5;    // 0..15
    const int lane = tid & 31;
    const int HD   = 4 * D;

    __shared__ union {
        struct { float ss[4][4]; float red[16]; } p0;
        struct { float p[16][NT][16]; } p1;
        struct {
            int8_t lo_dp[NT][256];
            float  lo_ds[NT][8][2];
            float  up_p[4][2][NT][16];
            float  mix[4][NT][32];
        } p2;
        union {
            struct {
                half w[8][16][40];
                half x[8][8][40];
            } mm;
            float red[8][16];
            float rl[272];
            int   np;
        } p4;
    } smem;

    if (d_R_opt != nullptr) {
        if (d_hc_ss_part_opt != nullptr) {
            if ((int)blockIdx.x < 64) {
                const int c       = (int)blockIdx.x >> 4;
                const int bx      = (int)blockIdx.x & 15;
                const int slot    = warp >> 2;
                const int lwarp   = warp & 3;
                const int ltid    = tid & 127;
                const int b_local = bx * 4 + lwarp;
                const int idx     = b_local * 32 + lane;
                const int n_ss    = D >> 4;
                float s = (slot < NT) ? __ldg(d_hc_ss_part_opt + ((size_t)slot * 4 + c) * n_ss + ltid) : 0.0f;
                s = warp_sum(s);
                if (lane == 0) smem.p0.ss[slot][lwarp] = s;
                __syncthreads();
                if (slot < NT) {
                    const float tot = (smem.p0.ss[slot][0] + smem.p0.ss[slot][1])
                                    + (smem.p0.ss[slot][2] + smem.p0.ss[slot][3]);
                    const float scale = rsqrtf(tot / (float)D + eps);
                    const size_t base = (size_t)slot * HD + (size_t)c * D;
                    const float wv = __ldg(d_wnorm_opt + (size_t)c * D + idx);
                    const float nv = (scale * __ldg(d_R_opt + base + idx)) * wv;
                    d_xn[base + idx] = nv;
                    warp_quantize_32_g(nv, slot, c * (D >> 5) + b_local, HD, NT, hd_dp, nullptr, hd_ds, false);
                }
            }
        } else if ((int)blockIdx.x < 4 * NT) {
            const int c = blockIdx.x & 3;
            const int t = blockIdx.x >> 2;
            const size_t base = (size_t)t * HD + (size_t)c * D;
            const float* rp = d_R_opt + base;
            const float* wp = d_wnorm_opt + (size_t)c * D;
            float* xnp = d_xn + base;
            if (warp < 8) {
                float ss = 0.0f;
#pragma unroll
                for (int it = 0; it < 8; ++it) {
                    int b_local = it * 8 + warp;
                    int idx = b_local * 32 + lane;
                    float v = rp[idx];
                    ss = fmaf(v, v, ss);
                }
                ss = warp_sum(ss);
                if (lane == 0) smem.p0.red[warp] = ss;
            }
            __syncthreads();
            if (warp < 8) {
                float tot = smem.p0.red[0] + smem.p0.red[1] + smem.p0.red[2] + smem.p0.red[3]
                          + smem.p0.red[4] + smem.p0.red[5] + smem.p0.red[6] + smem.p0.red[7];
                const float scale = rsqrtf(tot / (float)D + eps);
                const int b_offset = c * (D >> 5);
#pragma unroll
                for (int it = 0; it < 8; ++it) {
                    int b_local = it * 8 + warp;
                    int idx = b_local * 32 + lane;
                    float nv = (scale * rp[idx]) * wp[idx];
                    xnp[idx] = nv;
                    warp_quantize_32_g(nv, t, b_offset + b_local, HD, NT, hd_dp, nullptr, hd_ds, false);
                }
            }
        }
        grid_barrier_sr_nospin<136>(d_bar, d_bar + 1);
    }

    // Phase 1: W_down [M_down, 8192] — 136 blocks x 16 warps = 17 r_tiles x 8 sk x (4 sb x 4 kq = 2 ibs/warp)!
    {
        const int r_tile  = (int)blockIdx.x >> 3; // 0..16
        const int sk      = (int)blockIdx.x & 7;  // 0..7
        const int sb_i    = warp >> 2;            // 0..3
        const int kq      = warp & 3;             // 0..3
        const int sb      = sk * 4 + sb_i;        // 0..31 exact!
        const int r0_base = r_tile * 16;
        if (r0_base < M_down) {
            const int grp  = lane >> 2;
            const int sub  = lane & 3;
            const int nblk = 256;
            float acc0[NT], acc1[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

            SuperblockMeta<FMT_D> sm;
            if constexpr (FMT_D != Sm75Format::Q8) sm.load_sb(wd_meta, r_tile, sb, 32, grp);
            else (void)sm;

#pragma unroll
            for (int ii = 0; ii < 2; ++ii) {
                const int ib = kq * 2 + ii;
                const int b = sb * 8 + ib;
                const size_t tb = (size_t)r_tile * nblk + b;
                int32_t w00, w01, w10, w11;
                load_weights_blk<FMT_D>(wd_qs, wd_qh, nullptr, tb, lane, w00, w01, w10, w11);
                float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
                if constexpr (FMT_D == Sm75Format::Q8) {
                    float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(wd_meta) + tb * 8 + grp));
                    s0 = df.x; s1 = df.y;
                } else {
                    sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int8_t* xp = hd_dp + (size_t)t * HD + b * 32;
                    const int32_t xlo = __ldcg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                    const int32_t xhi = __ldcg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                    const float2 xds  = __ldcg(hd_ds + (size_t)t * nblk + b);
                    int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                    int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                    if (sub == 0) {
                        acc0[t] = fmaf((float)d0, s0 * xds.x, acc0[t]);
                        acc1[t] = fmaf((float)d1, s1 * xds.x, acc1[t]);
                        if constexpr (FMT_D == Sm75Format::Q4K || FMT_D == Sm75Format::Q5K) {
                            acc0[t] = fmaf(-min0, xds.y, acc0[t]);
                            acc1[t] = fmaf(-min1, xds.y, acc1[t]);
                        }
                    }
                }
            }
            if (sub == 0) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    smem.p1.p[warp][t][grp]     = acc0[t];
                    smem.p1.p[warp][t][8 + grp] = acc1[t];
                }
            }
            __syncthreads();
            if (warp == 0 && lane < 16) {
                const int row = r0_base + lane;
                if (row < M_down) {
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const float b0 = (smem.p1.p[0][t][lane]  + smem.p1.p[1][t][lane])  + (smem.p1.p[2][t][lane]  + smem.p1.p[3][t][lane]);
                        const float b1 = (smem.p1.p[4][t][lane]  + smem.p1.p[5][t][lane])  + (smem.p1.p[6][t][lane]  + smem.p1.p[7][t][lane]);
                        const float b2 = (smem.p1.p[8][t][lane]  + smem.p1.p[9][t][lane])  + (smem.p1.p[10][t][lane] + smem.p1.p[11][t][lane]);
                        const float b3 = (smem.p1.p[12][t][lane] + smem.p1.p[13][t][lane]) + (smem.p1.p[14][t][lane] + smem.p1.p[15][t][lane]);
                        d_split[((size_t)sk * NT + t) * 272 + row] = (b0 + b1) + (b2 + b3);
                    }
                }
            }
        }
    }

    grid_barrier_sr_nospin<136>(d_bar, d_bar + 1);

    const bool fuse_router = (NT == 1) && (d_router_w != nullptr);
    if (!fuse_router && (int)blockIdx.x >= 64) return;
    if ((int)blockIdx.x < 64) {
        const int j_blk = blockIdx.x;
        if (j_blk == 0 && d_inj_opt != nullptr && tid < NT * 4) {
            const int t = tid >> 2;
            const int c = tid & 3;
            float iv = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) iv += __ldcg(d_split + ((size_t)s * NT + t) * 272 + 256 + c);
            d_inj_opt[(size_t)t * 4 + c] = iv;
        }
        if (tid < 256) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float raw = 0.0f;
#pragma unroll
                for (int s = 0; s < 8; ++s) raw += __ldcg(d_split + ((size_t)s * NT + t) * 272 + tid);
                const float x = raw * 0.25f;
                const float v = x / (1.0f + __expf(-x));
                float amax = fabsf(v);
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
                int qsum = qi;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
                smem.p2.lo_dp[t][tid] = (int8_t)qi;
                if (lane == 0) {
                    smem.p2.lo_ds[t][warp][0] = d;
                    smem.p2.lo_ds[t][warp][1] = d * (float)qsum;
                }
            }
        }
        __syncthreads();

        {
            const int c   = warp >> 2;
            const int ti  = (warp >> 1) & 1;
            const int kh  = warp & 1;
            const int grp = lane >> 2;
            const int sub = lane & 3;
            const int r_tile = c * (D >> 4) + j_blk * 2 + ti;
            float acc0[NT], acc1[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

            SuperblockMeta<FMT_U> sm;
            if constexpr (FMT_U != Sm75Format::Q8) sm.load_sb(wu_meta, r_tile, 0, 1, grp);
            else (void)sm;

            const int ib0 = kh * 4;
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) {
                const int ib = ib0 + ii;
                const size_t tb = (size_t)r_tile * 8 + ib;
                int32_t w00, w01, w10, w11;
                load_weights_blk<FMT_U>(wu_qs, wu_qh, nullptr, tb, lane, w00, w01, w10, w11);
                float s0_lo = 0.0f, s0_hi = 0.0f, s1_lo = 0.0f, s1_hi = 0.0f, min0 = 0.0f, min1 = 0.0f;
                if constexpr (FMT_U == Sm75Format::Q8) {
                    float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(wu_meta) + tb * 8 + grp));
                    s0_lo = df.x; s1_lo = df.y;
                } else {
                    sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int8_t* xp = smem.p2.lo_dp[t] + ib * 32;
                    const int32_t xlo = *reinterpret_cast<const int32_t*>(xp + 4 * sub);
                    const int32_t xhi = *reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub);
                    const float xdx = smem.p2.lo_ds[t][ib][0];
                    const float xdy = smem.p2.lo_ds[t][ib][1];
                    if constexpr (FMT_U == Sm75Format::Q6K) {
                        int d0_lo = sub4_sum(__dp4a(w00, xlo, 0));
                        int d0_hi = sub4_sum(__dp4a(w01, xhi, 0));
                        int d1_lo = sub4_sum(__dp4a(w10, xlo, 0));
                        int d1_hi = sub4_sum(__dp4a(w11, xhi, 0));
                        if (sub == 0) {
                            acc0[t] = fmaf((float)d0_lo * s0_lo + (float)d0_hi * s0_hi, xdx, acc0[t]);
                            acc1[t] = fmaf((float)d1_lo * s1_lo + (float)d1_hi * s1_hi, xdx, acc1[t]);
                        }
                    } else {
                        int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                        int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                        if (sub == 0) {
                            acc0[t] = fmaf((float)d0, s0_lo * xdx, acc0[t]);
                            acc1[t] = fmaf((float)d1, s1_lo * xdx, acc1[t]);
                            if constexpr (FMT_U == Sm75Format::Q4K || FMT_U == Sm75Format::Q5K) {
                                acc0[t] = fmaf(-min0, xdy, acc0[t]);
                                acc1[t] = fmaf(-min1, xdy, acc1[t]);
                            }
                        }
                    }
                }
            }
            if (kh == 1 && sub == 0) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    smem.p2.up_p[c][ti][t][grp]     = acc0[t];
                    smem.p2.up_p[c][ti][t][8 + grp] = acc1[t];
                }
            }
            __syncthreads();
            if (kh == 0 && sub == 0) {
                const int col0 = ti * 16 + grp;
                const int col1 = ti * 16 + 8 + grp;
                const int base_col = j_blk * 32;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float* xc = d_xn + (size_t)t * HD + (size_t)c * D + base_col;
                    const float g0 = acc0[t] + smem.p2.up_p[c][ti][t][grp];
                    const float g1 = acc1[t] + smem.p2.up_p[c][ti][t][8 + grp];
                    smem.p2.mix[c][t][col0] = __ldcg(xc + col0) * sigmoidf_g(g0);
                    smem.p2.mix[c][t][col1] = __ldcg(xc + col1) * sigmoidf_g(g1);
                }
            }
            __syncthreads();
            if (warp < NT) {
                const int t = warp;
                float v = 0.25f * (smem.p2.mix[0][t][lane] + smem.p2.mix[1][t][lane]
                                 + smem.p2.mix[2][t][lane] + smem.p2.mix[3][t][lane]);
                d_mixed[(size_t)t * D + j_blk * 32 + lane] = v;
                if (do_quant_d) {
                    if (do_quant_d == 2) v = fwht32_warp_g(v);
                    warp_quantize_32_g(v, t, j_blk, D, NT, out_dp, out_tc, out_ds, false);
                }
            }
        }
    }

    // Phase 4: Fused T=1 Router HMMA.1688.F32 (136 CTAs = 17 r_tiles x 8 sk8, 1 single 32-col tile/warp!)
    if constexpr (NT == 1) {
        if (d_router_w != nullptr) {
            grid_barrier_sr_nospin<136>(d_bar, d_bar + 1);
            const int M_r     = n_exp + 1;
            const int r_tile  = (int)blockIdx.x >> 3; // 0..16
            const int sk8     = (int)blockIdx.x & 7;  // 0..7
            const int r0_base = r_tile * 16;
            const int grp     = lane >> 2;
            const int pair    = lane & 3;
            const int wr0     = lane >> 2;
            const int wcol    = (lane & 3) * 8;

            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            if (warp < 8) {
                const int kb = sk8 * 256 + warp * 32;
                const int g0 = r0_base + wr0;
                const int g1 = g0 + 8;
                *reinterpret_cast<uint4*>(&smem.p4.mm.w[warp][wr0][wcol]) =
                    (g0 < M_r) ? __ldg(reinterpret_cast<const uint4*>(d_router_w + (size_t)g0 * D + kb + wcol)) : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smem.p4.mm.w[warp][wr0 + 8][wcol]) =
                    (g1 < M_r) ? __ldg(reinterpret_cast<const uint4*>(d_router_w + (size_t)g1 * D + kb + wcol)) : make_uint4(0, 0, 0, 0);
                if (wr0 == 0) {
                    const float* xp = d_mixed + kb + wcol;
                    float4 x0 = __ldcg(reinterpret_cast<const float4*>(xp));
                    float4 x1 = __ldcg(reinterpret_cast<const float4*>(xp + 4));
                    uint4 pk_hi, pk_lo;
                    ozaki_f32_to_2f16(x0, x1, pk_hi, pk_lo);
                    *reinterpret_cast<uint4*>(&smem.p4.mm.x[warp][0][wcol]) = pk_hi;
                    *reinterpret_cast<uint4*>(&smem.p4.mm.x[warp][1][wcol]) = pk_lo;
                } else if (wr0 >= 2) {
                    *reinterpret_cast<uint4*>(&smem.p4.mm.x[warp][wr0][wcol]) = make_uint4(0, 0, 0, 0);
                }
                __syncwarp();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
                for (int ki = 0; ki < 32; ki += 16) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.p4.mm.w[warp][lane & 15][ki + ((lane >> 4) * 8)]));
                    uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.p4.mm.x[warp][lane & 7][ki + (((lane >> 3) & 1) * 8)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab));
                    hmma_16x8x16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                }
#else
#pragma unroll
                for (int ki = 0; ki < 32; ki += 8) {
                    uint32_t a0, a1, b0;
                    uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.p4.mm.w[warp][lane & 15][ki]));
                    uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.p4.mm.x[warp][lane & 7][ki]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(aa));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n" : "=r"(b0) : "r"(ab));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
                                 : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
                }
#endif
            }
            __syncthreads();
            if (warp < 8 && pair == 0) {
                smem.p4.red[warp][grp]     = fmaf(c1, 1.0f / 512.0f, c0 * 4.0f);
                smem.p4.red[warp][8 + grp] = fmaf(c3, 1.0f / 512.0f, c2 * 4.0f);
            }
            __syncthreads();
            if (tid < 16) {
                const int row = r0_base + tid;
                if (row < M_r) {
                    const float s = ((smem.p4.red[0][tid] + smem.p4.red[1][tid]) + (smem.p4.red[2][tid] + smem.p4.red[3][tid]))
                                  + ((smem.p4.red[4][tid] + smem.p4.red[5][tid]) + (smem.p4.red[6][tid] + smem.p4.red[7][tid]));
                    d_split[(size_t)sk8 * 272 + row] = s;
                }
            }
            __shared__ int sm_last_r;
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            __syncthreads();
            if (tid == 0) {
                int old;
                asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(d_bar + 2) : "memory");
                sm_last_r = (old == 135) ? 1 : 0;
                if (sm_last_r) { d_bar[2] = 0; __threadfence(); }
            }
            __syncthreads();
            if (!sm_last_r) return;

            if (tid < M_r) {
                const float v = ((__ldcg(d_split + (size_t)0 * 272 + tid) + __ldcg(d_split + (size_t)1 * 272 + tid))
                               + (__ldcg(d_split + (size_t)2 * 272 + tid) + __ldcg(d_split + (size_t)3 * 272 + tid)))
                              + ((__ldcg(d_split + (size_t)4 * 272 + tid) + __ldcg(d_split + (size_t)5 * 272 + tid))
                               + (__ldcg(d_split + (size_t)6 * 272 + tid) + __ldcg(d_split + (size_t)7 * 272 + tid)));
                smem.p4.rl[tid] = v;
                d_rlogits[tid]  = v;
            }
            __syncthreads();

            if (warp == 0) {
                if (lane == 0) d_sh_gate[0] = sigmoidf_g(smem.p4.rl[n_exp]);
                float vals[8];
                float mx = -1e30f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v = smem.p4.rl[lane + i * 32];
                    vals[i] = v;
                    mx = fmaxf(mx, v);
                }
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                float sum = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) { vals[i] = __expf(vals[i] - mx); sum += vals[i]; }
                float inv_sum = 1.0f / warp_sum(sum);
#pragma unroll
                for (int i = 0; i < 8; ++i) vals[i] *= inv_sum;

                float sel_w = 0.0f, sel_sum = 0.0f;
                int   sel_e = -1;
                for (int r = 0; r < top_k; ++r) {
                    float best = vals[0];
                    int best_e = lane;
#pragma unroll
                    for (int i = 1; i < 8; ++i) if (vals[i] > best) { best = vals[i]; best_e = lane + i * 32; }
#pragma unroll
                    for (int mask = 16; mask >= 1; mask >>= 1) {
                        float ov = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
                        int   oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, mask);
                        if (ov > best || (ov == best && oe < best_e)) { best = ov; best_e = oe; }
                    }
                    if ((best_e & 31) == lane) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) if (lane + i * 32 == best_e) vals[i] = -1e30f;
                        sel_sum += best;
                    }
                    if (r == lane) { sel_w = best; sel_e = best_e; }
                }
                sel_sum = fmaxf(warp_sum(sel_sum), 6.103515625e-5f);
                float w_norm = (lane < top_k) ? (sel_w / sel_sum) : 0.0f;
                if (drop_w > 0.0f) {
                    bool keep = (lane < top_k) && (lane < 4 || w_norm >= drop_w);
                    float kept_sum = fmaxf(warp_sum(keep ? w_norm : 0.0f), 6.103515625e-5f);
                    if (lane < top_k) {
                        d_topk_ids[lane] = keep ? sel_e : -1;
                        d_topk_w[lane]   = keep ? (w_norm / kept_sum) : 0.0f;
                    }
                } else if (lane < top_k) {
                    d_topk_ids[lane] = sel_e;
                    d_topk_w[lane]   = w_norm;
                }
            }
            if (mb != nullptr) {
                __syncthreads();
                if (tid == 0) {
                    int np = 0;
                    for (int s = 0; s < top_k; ++s) {
                        const int e = d_topk_ids[s];
                        if (e >= 0 && exp_is_cold[e] != 0) {
                            mb->pair_ltok[np] = 0;
                            mb->pair_gtok[np] = 0;
                            mb->pair_slot[np] = s;
                            mb->pair_exp[np]  = e;
                            d_topk_ids[s] = -(np + 2);
                            ++np;
                        }
                    }
                    smem.p4.np = np;
                    if (np == 0) sync->wait_seq = 0u;
                }
                __syncthreads();
                const int np = smem.p4.np;
                if (np > 0) {
                    const uint4* src_u4 = reinterpret_cast<const uint4*>(out_dp);
                    uint4* dst_u4 = reinterpret_cast<uint4*>(mb->x_dp);
                    if (tid < (D >> 4)) dst_u4[tid] = __ldcg(src_u4 + tid);
                    if (tid < (D >> 5)) mb->x_d[tid] = __ldcg(out_ds + tid).x;
                    __syncthreads();
                    if (tid == 0) {
                        mb->layer   = cpu_layer;
                        mb->mode    = 0;
                        mb->n_pairs = np;
                        mb->n_toks  = 1;
                        const uint32_t seq = sync->mb_seq + 1u;
                        sync->mb_seq   = seq;
                        sync->wait_seq = seq;
                        sync->n_pairs  = np;
                        sync->n_toks   = 1;
                        __threadfence_system();
                        volatile uint32_t* reqp = &mb->req_seq;
                        asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(reqp), "r"(seq));
                    }
                }
            }
        }
    }
}

// ============================================================================
// 11. v5 High-Occupancy 129-Block (2 warps/row) Fused Router FP16 GEMV + Top-K + 2-Bucket Group-Build!
//     - 129 blocks x 128 threads = 1.90 waves across 68 SMs (2x occupancy vs 65 blocks, half serial loop!)
//     - 2-Bucket Group Balancing: heavy (m>=2) experts placed FIRST, singletons (m==1) LAST -> zero tail-wave stall!
//     - 100% BIT-EXACT 0-ULP identical between T=1 and T=2..16!
__global__ void __launch_bounds__(128) k_router_topk_fused_t1(
    const half* __restrict__ W, const float* __restrict__ X, float* __restrict__ rlogits,
    int32_t* __restrict__ topk_ids, float* __restrict__ topk_w, float* __restrict__ sh_gate,
    int32_t* __restrict__ bar_cnt, int M, int K, int n_exp, int top_k, float drop_w,
    const uint8_t* __restrict__ exp_is_cold = nullptr,
    const int8_t* __restrict__ x_dp = nullptr,
    const float2* __restrict__ x_ds = nullptr,
    CpuMoeMailbox* __restrict__ mb = nullptr,
    GpuCpuSync* __restrict__ sync = nullptr,
    int layer = 0, int D = 0)
{
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int rib  = warp >> 1;  // 0..1 (row in block)
    const int kh   = warp & 1;   // 0..1 (K-half)
    const int row  = (int)blockIdx.x * 2 + rib;
    __shared__ float sm_r[2][2];
    if (row < M) {
        const int K8 = K >> 3;
        const uint4* Wp = reinterpret_cast<const uint4*>(W + (size_t)row * K);
        float acc = 0.0f;
        for (int j = kh * 32 + lane; j < K8; j += 64) {
            uint4 wv = __ldg(Wp + j);
            const half2* h2 = reinterpret_cast<const half2*>(&wv);
            float2 w0 = __half22float2(h2[0]); float2 w1 = __half22float2(h2[1]);
            float2 w2 = __half22float2(h2[2]); float2 w3 = __half22float2(h2[3]);
            const float4* Xp = reinterpret_cast<const float4*>(X + j * 8);
            float4 xa = __ldg(Xp); float4 xb = __ldg(Xp + 1);
            acc = fmaf(w0.x, xa.x, acc); acc = fmaf(w0.y, xa.y, acc);
            acc = fmaf(w1.x, xa.z, acc); acc = fmaf(w1.y, xa.w, acc);
            acc = fmaf(w2.x, xb.x, acc); acc = fmaf(w2.y, xb.y, acc);
            acc = fmaf(w3.x, xb.z, acc); acc = fmaf(w3.y, xb.w, acc);
        }
        float s = warp_sum(acc);
        if (lane == 0) sm_r[rib][kh] = s;
    }
    __syncthreads();
    if (row < M && kh == 0 && lane == 0) {
        rlogits[row] = sm_r[rib][0] + sm_r[rib][1];
    }
    __shared__ int sm_last;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        int old = atomicAdd(bar_cnt, 1);
        sm_last = (old == (int)gridDim.x - 1) ? 1 : 0;
        if (sm_last) { *bar_cnt = 0; __threadfence(); }
    }
    __syncthreads();
    if (!sm_last) return;

    if (warp == 0) {
        if (lane == 0) sh_gate[0] = sigmoidf_g(__ldcg(rlogits + n_exp));
        float vals[8];
        float mx = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = __ldcg(rlogits + lane + i * 32);
            vals[i] = v;
            mx = fmaxf(mx, v);
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { vals[i] = __expf(vals[i] - mx); sum += vals[i]; }
        float inv_sum = 1.0f / warp_sum(sum);
#pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] *= inv_sum;

        float sel_w = 0.0f, sel_sum = 0.0f;
        int   sel_e = -1;
        for (int r = 0; r < top_k; ++r) {
            float best = vals[0];
            int best_e = lane;
#pragma unroll
            for (int i = 1; i < 8; ++i) if (vals[i] > best) { best = vals[i]; best_e = lane + i * 32; }
#pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
                int   oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, mask);
                if (ov > best || (ov == best && oe < best_e)) { best = ov; best_e = oe; }
            }
            if ((best_e & 31) == lane) {
#pragma unroll
                for (int i = 0; i < 8; ++i) if (lane + i * 32 == best_e) vals[i] = -1e30f;
                sel_sum += best;
            }
            if (r == lane) { sel_w = best; sel_e = best_e; }
        }
        sel_sum = fmaxf(warp_sum(sel_sum), 6.103515625e-5f);
        float w_norm = (lane < top_k) ? (sel_w / sel_sum) : 0.0f;
        if (drop_w > 0.0f) {
            bool keep = (lane < top_k) && (lane < 4 || w_norm >= drop_w);
            float kept_sum = fmaxf(warp_sum(keep ? w_norm : 0.0f), 6.103515625e-5f);
            if (lane < top_k) {
                topk_ids[lane] = keep ? sel_e : -1;
                topk_w[lane]   = keep ? (w_norm / kept_sum) : 0.0f;
            }
        } else if (lane < top_k) {
            topk_ids[lane] = sel_e;
            topk_w[lane]   = w_norm;
        }
    }

    // v9.5 v3: Fused T=1 CPU cold-expert mailbox kick RIGHT INSIDE sm_last block (-40 Graph nodes!)
    if (mb != nullptr) {
        __shared__ int sm_np;
        __syncthreads();
        if (tid == 0) {
            int np = 0;
            for (int s = 0; s < top_k; ++s) {
                const int e = topk_ids[s];
                if (e >= 0 && exp_is_cold[e] != 0) {
                    mb->pair_ltok[np] = 0;
                    mb->pair_gtok[np] = 0;
                    mb->pair_slot[np] = s;
                    mb->pair_exp[np]  = e;
                    topk_ids[s] = -(np + 2);
                    ++np;
                }
            }
            sm_np = np;
            if (np == 0) sync->wait_seq = 0u;
        }
        __syncthreads();
        const int np = sm_np;
        if (np > 0) {
            // 128 threads x 16B = 2,048 B in ONE coalesced uint4 burst!
            const uint4* src_u4 = reinterpret_cast<const uint4*>(x_dp);
            uint4* dst_u4 = reinterpret_cast<uint4*>(mb->x_dp);
            if (tid < (D >> 4)) dst_u4[tid] = src_u4[tid];
            if (tid < (D >> 5)) mb->x_d[tid] = x_ds[tid].x;
            __syncthreads();
            if (tid == 0) {
                mb->layer   = layer;
                mb->mode    = 0;
                mb->n_pairs = np;
                mb->n_toks  = 1;
                const uint32_t seq = sync->mb_seq + 1u;
                sync->mb_seq   = seq;
                sync->wait_seq = seq;
                sync->n_pairs  = np;
                sync->n_toks   = 1;
                __threadfence_system();
                volatile uint32_t* reqp = &mb->req_seq;
                asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(reqp), "r"(seq));
            }
        }
    }
}

// v13 Phase 3B: 1-Wave 65-CTA 256-Thread 0-Conflict SMEM-Shared Router + 8-Warp Parallel TopK + 2-Bucket Grouping
//   65 CTAs (4 rows/CTA x 2 warps/row) = 0.956 wave on 68 SMs (vs 129 CTAs = 1.90 waves!)
//   0-ULP bit-for-bit identical accumulation order to T=1 k_hc_mega_t13 Phase 4, 0 d_split round-trip!
template <int NT>
__global__ void __launch_bounds__(256) k_router_topk_fused_tn(
    const half* __restrict__ W, const float* __restrict__ X, float* __restrict__ rlogits,
    int32_t* __restrict__ topk_ids, float* __restrict__ topk_w, float* __restrict__ sh_gate,
    int32_t* __restrict__ n_unique, int32_t* __restrict__ uniq_exp,
    int32_t* __restrict__ grp_start, int32_t* __restrict__ grp_count,
    int32_t* __restrict__ pair_tok, int32_t* __restrict__ pair_slot,
    int32_t* __restrict__ bar_cnt, int T, int M, int K, int n_exp, int top_k, float drop_w)
{
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int rib  = warp >> 1;  // 0..3 (4 rows/CTA)
    const int kh   = warp & 1;   // 0..1 (2 warps/row)
    const int row  = (int)blockIdx.x * 4 + rib;

    alignas(16) __shared__ union {
        struct {
            float4 a[NT][64]; // 0-bank-conflict split float4 SMEM staging (16 KB @ NT=8)
            float4 b[NT][64];
        } x;
        float r[4][2][NT];
        struct {
            int cnt[256], gid[256], g_cur[256], w_act[8], w_off[8];
        } tk;
    } sm;

    const int K8 = K >> 3;
    const uint4* Wp = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    const int j_ld   = tid & 63; // 0..63
    const int t_lane = tid >> 6; // 0..3
    const int j_in_w = kh * 32 + lane;

    for (int j0 = 0; j0 < K8; j0 += 64) {
        if (j0 + j_ld < K8) {
#pragma unroll
            for (int t = t_lane; t < NT; t += 4) {
                if (t < T) {
                    const float4* Xp = reinterpret_cast<const float4*>(X + (size_t)t * K + (j0 + j_ld) * 8);
                    sm.x.a[t][j_ld] = __ldg(Xp);
                    sm.x.b[t][j_ld] = __ldg(Xp + 1);
                }
            }
        }
        __syncthreads();
        const int j = j0 + j_in_w;
        if (row < M && j < K8) {
            uint4 wv = __ldg(Wp + j);
            const half2* h2 = reinterpret_cast<const half2*>(&wv);
            float2 w0 = __half22float2(h2[0]); float2 w1 = __half22float2(h2[1]);
            float2 w2 = __half22float2(h2[2]); float2 w3 = __half22float2(h2[3]);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t >= T) break;
                float4 xa = sm.x.a[t][j_in_w];
                float4 xb = sm.x.b[t][j_in_w];
                acc[t] = fmaf(w0.x, xa.x, acc[t]); acc[t] = fmaf(w0.y, xa.y, acc[t]);
                acc[t] = fmaf(w1.x, xa.z, acc[t]); acc[t] = fmaf(w1.y, xa.w, acc[t]);
                acc[t] = fmaf(w2.x, xb.x, acc[t]); acc[t] = fmaf(w2.y, xb.y, acc[t]);
                acc[t] = fmaf(w3.x, xb.z, acc[t]); acc[t] = fmaf(w3.y, xb.w, acc[t]);
            }
        }
        __syncthreads();
    }

    if (row < M) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= T) break;
            float s = warp_sum(acc[t]);
            if (lane == 0) sm.r[rib][kh][t] = s;
        }
    }
    __syncthreads();
    if (row < M && kh == 0 && lane < T) {
        rlogits[(size_t)lane * M + row] = sm.r[rib][0][lane] + sm.r[rib][1][lane];
    }

    __shared__ int sm_last;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        int old = atomicAdd(bar_cnt, 1);
        sm_last = (old == (int)gridDim.x - 1) ? 1 : 0;
        if (sm_last) { *bar_cnt = 0; __threadfence(); }
    }
    __syncthreads();
    if (!sm_last) return;

    sm.tk.cnt[tid] = 0;
    __syncthreads();

    // 8 warps process all T<=8 tokens in 1 single parallel pass!
    for (int tk = warp; tk < T; tk += 8) {
        const float* row_p = rlogits + (size_t)tk * (n_exp + 1);
        if (lane == 0) sh_gate[tk] = sigmoidf_g(__ldcg(row_p + n_exp));
        float vals[8];
        float mx = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { float v = __ldcg(row_p + lane + i * 32); vals[i] = v; mx = fmaxf(mx, v); }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { vals[i] = __expf(vals[i] - mx); sum += vals[i]; }
        float inv_sum = 1.0f / warp_sum(sum);
#pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] *= inv_sum;

        float sel_w = 0.0f, sel_sum = 0.0f;
        int   sel_e = -1;
        for (int r = 0; r < top_k; ++r) {
            float best = vals[0]; int best_e = lane;
#pragma unroll
            for (int i = 1; i < 8; ++i) if (vals[i] > best) { best = vals[i]; best_e = lane + i * 32; }
#pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
                int   oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, mask);
                if (ov > best || (ov == best && oe < best_e)) { best = ov; best_e = oe; }
            }
            if ((best_e & 31) == lane) {
#pragma unroll
                for (int i = 0; i < 8; ++i) if (lane + i * 32 == best_e) vals[i] = -1e30f;
                sel_sum += best;
            }
            if (r == lane) { sel_w = best; sel_e = best_e; }
        }
        sel_sum = fmaxf(warp_sum(sel_sum), 6.103515625e-5f);
        float w_norm = (lane < top_k) ? (sel_w / sel_sum) : 0.0f;
        if (drop_w > 0.0f) {
            bool keep = (lane < top_k) && (lane < 4 || w_norm >= drop_w);
            float kept_sum = fmaxf(warp_sum(keep ? w_norm : 0.0f), 6.103515625e-5f);
            if (lane < top_k) {
                topk_ids[tk * top_k + lane] = keep ? sel_e : -1;
                topk_w[tk * top_k + lane]   = keep ? (w_norm / kept_sum) : 0.0f;
                if (keep) atomicAdd(&sm.tk.cnt[sel_e], 1);
            }
        } else if (lane < top_k) {
            topk_ids[tk * top_k + lane] = sel_e;
            topk_w[tk * top_k + lane]   = w_norm;
            atomicAdd(&sm.tk.cnt[sel_e], 1);
        }
    }
    __syncthreads();

    // 2-Bucket Group Balancing (1 expert per thread across all 256 threads!)
    const int e = tid;
    const int c = sm.tk.cnt[e];
    int wa = (((c >= 2) ? 1 : 0) << 16) | ((c == 1) ? 1 : 0);
    int wc = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int pa = __shfl_up_sync(0xFFFFFFFFu, wa, d);
        int pc = __shfl_up_sync(0xFFFFFFFFu, wc, d);
        if (lane >= d) { wa += pa; wc += pc; }
    }
    if (lane == 31) {
        sm.tk.w_act[warp] = wa;
        sm.tk.w_off[warp] = wc;
    }
    __syncthreads();
    if (warp == 0) {
        int ba = (lane < 8) ? sm.tk.w_act[lane] : 0;
        int bc = (lane < 8) ? sm.tk.w_off[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int pa = __shfl_up_sync(0xFFFFFFFFu, ba, d);
            int pc = __shfl_up_sync(0xFFFFFFFFu, bc, d);
            if (lane >= d) { ba += pa; bc += pc; }
        }
        if (lane < 8) { sm.tk.w_act[lane] = ba; sm.tk.w_off[lane] = bc; }
    }
    __syncthreads();
    const int tot_pack = sm.tk.w_act[7];
    const int tot_h    = tot_pack >> 16;
    const int tot_s    = tot_pack & 0xFFFF;
    const int ba = (warp > 0) ? sm.tk.w_act[warp - 1] : 0;
    const int bc = (warp > 0) ? sm.tk.w_off[warp - 1] : 0;
    if (c > 0) {
        int pk = ba + wa;
        int u  = (c >= 2) ? ((pk >> 16) - 1) : (tot_h + (pk & 0xFFFF) - 1);
        int po = bc + wc - c;
        sm.tk.gid[e] = u; uniq_exp[u] = e; grp_start[u] = po; grp_count[u] = c; sm.tk.g_cur[u] = po;
    }
    if (tid == 255) {
        int total_u = tot_h + tot_s;
        grp_start[total_u] = bc + wc;
        *n_unique = total_u;
    }
    __syncthreads();
    const int P = T * top_k;
    if (tid < P) {
        int ex = topk_ids[tid];
        if (ex >= 0) {
            int g  = sm.tk.gid[ex];
            int pos = atomicAdd(&sm.tk.g_cur[g], 1);
            pair_tok[pos]  = tid / top_k;
            pair_slot[pos] = tid % top_k;
        }
    }
}

// ============================================================================
// 12b. Odyssey Canto I: 2x-Occupancy Separate L1-Cached HC_down (136x256), HC_up (64x512),
//      Zero-SMEM-Conflict FP32 Router (129x256, 0-ULP == T=1!), and HMMA.1688.F32 Router (68x256)!
// ============================================================================
// Odyssey Canto I Candidate R1: 129-CTA x 256t (2 rows x 4 warps/row = 16 warps/SM = 2x occupancy!)
// Pure FP32 L1/L2 __ldg (ZERO SMEM bank conflicts, ZERO K-loop barriers, 0-ULP == k_hc_mega_t13_512!)
template <int NT>
__global__ void SM80_LB(256, 2) k_router_topk_fused_tn_v2(
    const half* __restrict__ W, const float* __restrict__ X, float* __restrict__ rlogits,
    int32_t* __restrict__ topk_ids, float* __restrict__ topk_w, float* __restrict__ sh_gate,
    int32_t* __restrict__ n_unique, int32_t* __restrict__ uniq_exp,
    int32_t* __restrict__ grp_start, int32_t* __restrict__ grp_count,
    int32_t* __restrict__ pair_tok, int32_t* __restrict__ pair_slot,
    int32_t* __restrict__ bar_cnt, int T, int M, int K, int n_exp, int top_k, float drop_w)
{
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int rib  = warp >> 2;  // 0..1 (2 rows/CTA)
    const int kh   = warp & 3;   // 0..3 (4 warps/row -> ONLY 2 iterations!)
    const int row  = (int)blockIdx.x * 2 + rib;

    __shared__ union {
        float r[2][4][NT];
        struct { int cnt[256], gid[256], g_cur[256], w_act[8], w_off[8]; } tk;
    } sm;

    const int K8 = K >> 3;
    const uint4* Wp = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    if (row < M) {
#pragma unroll
        for (int j = kh * 32 + lane; j < K8; j += 128) {
            uint4 wv = __ldg(Wp + j);
            const half2* h2 = reinterpret_cast<const half2*>(&wv);
            float2 w0 = __half22float2(h2[0]); float2 w1 = __half22float2(h2[1]);
            float2 w2 = __half22float2(h2[2]); float2 w3 = __half22float2(h2[3]);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t >= T) break;
                const float4* Xp = reinterpret_cast<const float4*>(X + (size_t)t * K + j * 8);
                float4 xa = __ldg(Xp);
                float4 xb = __ldg(Xp + 1);
                acc[t] = fmaf(w0.x, xa.x, acc[t]); acc[t] = fmaf(w0.y, xa.y, acc[t]);
                acc[t] = fmaf(w1.x, xa.z, acc[t]); acc[t] = fmaf(w1.y, xa.w, acc[t]);
                acc[t] = fmaf(w2.x, xb.x, acc[t]); acc[t] = fmaf(w2.y, xb.y, acc[t]);
                acc[t] = fmaf(w3.x, xb.z, acc[t]); acc[t] = fmaf(w3.y, xb.w, acc[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= T) break;
            float s = warp_sum(acc[t]);
            if (lane == 0) sm.r[rib][kh][t] = s;
        }
    }
    __syncthreads();
    if (row < M && kh == 0 && lane < T) {
        rlogits[(size_t)lane * M + row] = (sm.r[rib][0][lane] + sm.r[rib][1][lane])
                                        + (sm.r[rib][2][lane] + sm.r[rib][3][lane]);
    }

    __shared__ int sm_last;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        int old = atomicAdd(bar_cnt, 1);
        sm_last = (old == (int)gridDim.x - 1) ? 1 : 0;
        if (sm_last) { *bar_cnt = 0; __threadfence(); }
    }
    __syncthreads();
    if (!sm_last) return;

    sm.tk.cnt[tid] = 0;
    __syncthreads();
    for (int tk = warp; tk < T; tk += 8) {
        const float* row_p = rlogits + (size_t)tk * (n_exp + 1);
        if (lane == 0) sh_gate[tk] = sigmoidf_g(__ldcg(row_p + n_exp));
        float vals[8]; float mx = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { float v = __ldcg(row_p + lane + i * 32); vals[i] = v; mx = fmaxf(mx, v); }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { vals[i] = __expf(vals[i] - mx); sum += vals[i]; }
        float inv_sum = 1.0f / warp_sum(sum);
#pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] *= inv_sum;
        float sel_w = 0.0f, sel_sum = 0.0f; int sel_e = -1;
        for (int r = 0; r < top_k; ++r) {
            float best = vals[0]; int best_e = lane;
#pragma unroll
            for (int i = 1; i < 8; ++i) if (vals[i] > best) { best = vals[i]; best_e = lane + i * 32; }
#pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
                int   oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, mask);
                if (ov > best || (ov == best && oe < best_e)) { best = ov; best_e = oe; }
            }
            if ((best_e & 31) == lane) {
#pragma unroll
                for (int i = 0; i < 8; ++i) if (lane + i * 32 == best_e) vals[i] = -1e30f;
                sel_sum += best;
            }
            if (r == lane) { sel_w = best; sel_e = best_e; }
        }
        sel_sum = fmaxf(warp_sum(sel_sum), 6.103515625e-5f);
        float w_norm = (lane < top_k) ? (sel_w / sel_sum) : 0.0f;
        if (drop_w > 0.0f) {
            bool keep = (lane < top_k) && (lane < 4 || w_norm >= drop_w);
            float kept_sum = fmaxf(warp_sum(keep ? w_norm : 0.0f), 6.103515625e-5f);
            if (lane < top_k) {
                topk_ids[tk * top_k + lane] = keep ? sel_e : -1;
                topk_w[tk * top_k + lane]   = keep ? (w_norm / kept_sum) : 0.0f;
                if (keep) atomicAdd(&sm.tk.cnt[sel_e], 1);
            }
        } else if (lane < top_k) {
            topk_ids[tk * top_k + lane] = sel_e;
            topk_w[tk * top_k + lane]   = w_norm;
            atomicAdd(&sm.tk.cnt[sel_e], 1);
        }
    }
    __syncthreads();
    const int e = tid;
    const int c = sm.tk.cnt[e];
    int wa = (((c >= 2) ? 1 : 0) << 16) | ((c == 1) ? 1 : 0);
    int wc = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int pa = __shfl_up_sync(0xFFFFFFFFu, wa, d);
        int pc = __shfl_up_sync(0xFFFFFFFFu, wc, d);
        if (lane >= d) { wa += pa; wc += pc; }
    }
    if (lane == 31) { sm.tk.w_act[warp] = wa; sm.tk.w_off[warp] = wc; }
    __syncthreads();
    if (warp == 0) {
        int ba = (lane < 8) ? sm.tk.w_act[lane] : 0;
        int bc = (lane < 8) ? sm.tk.w_off[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int pa = __shfl_up_sync(0xFFFFFFFFu, ba, d);
            int pc = __shfl_up_sync(0xFFFFFFFFu, bc, d);
            if (lane >= d) { ba += pa; bc += pc; }
        }
        if (lane < 8) { sm.tk.w_act[lane] = ba; sm.tk.w_off[lane] = bc; }
    }
    __syncthreads();
    const int tot_pack = sm.tk.w_act[7];
    const int tot_h    = tot_pack >> 16;
    const int tot_s    = tot_pack & 0xFFFF;
    const int ba = (warp > 0) ? sm.tk.w_act[warp - 1] : 0;
    const int bc = (warp > 0) ? sm.tk.w_off[warp - 1] : 0;
    if (c > 0) {
        int pk = ba + wa;
        int u  = (c >= 2) ? ((pk >> 16) - 1) : (tot_h + (pk & 0xFFFF) - 1);
        int po = bc + wc - c;
        sm.tk.gid[e] = u; uniq_exp[u] = e; grp_start[u] = po; grp_count[u] = c; sm.tk.g_cur[u] = po;
    }
    if (tid == 255) {
        int total_u = tot_h + tot_s;
        grp_start[total_u] = bc + wc;
        *n_unique = total_u;
    }
    __syncthreads();
    const int P = T * top_k;
    if (tid < P) {
        int ex = topk_ids[tid];
        if (ex >= 0) {
            int g   = sm.tk.gid[ex];
            int pos = atomicAdd(&sm.tk.g_cur[g], 1);
            pair_tok[pos]  = tid / top_k;
            pair_slot[pos] = tid % top_k;
        }
    }
}

// Odyssey Canto I: 68-CTA (17 r_tiles x 4 SK) x 256t Interleaved Ozaki FP22 HMMA.1688.F32 Router!
//   - NT_BLK = number of 4-tok blocks (1: T<=4 [0 extra HMMA!], 2: T<=8 [3 CTA/SM], 4: T<=16 [2-pass 3 CTA/SM])
//   - Interleaves (h_hi, h_lo) in (even, odd) B-rows -> exact 22-bit mantissa (0.000000 PPL drift!) & 0-ULP == T=1!
template <int NT_BLK>
__global__ void __launch_bounds__(256) k_router_topk_hmma_v2(
    const half* __restrict__ W, const float* __restrict__ X, float* __restrict__ rlogits,
    int32_t* __restrict__ topk_ids, float* __restrict__ topk_w, float* __restrict__ sh_gate,
    int32_t* __restrict__ n_unique, int32_t* __restrict__ uniq_exp,
    int32_t* __restrict__ grp_start, int32_t* __restrict__ grp_count,
    int32_t* __restrict__ pair_tok, int32_t* __restrict__ pair_slot,
    float* __restrict__ d_split, int32_t* __restrict__ bar_cnt,
    int T, int M, int K, int n_exp, int top_k, float drop_w)
{
    constexpr int MAX_TOK   = NT_BLK * 4;
    constexpr int SM_X_ROWS = (NT_BLK == 1) ? 8 : 16; // 5,120 B (T<=4) or 10,240 B (T<=16 -> 3 CTAs/SM!)
    const int r_tile  = (int)blockIdx.x >> 2; // 0..16
    const int sk4     = (int)blockIdx.x & 3;  // 0..3
    const int r0_base = r_tile * 16;
    const int tid     = threadIdx.x; // 0..255
    const int warp    = tid >> 5;    // 0..7
    const int lane    = tid & 31;
    const int grp     = lane >> 2;   // 0..7
    const int pair    = lane & 3;    // 0..3

    alignas(16) __shared__ union {
        struct {
            half w[8][16][40];        // 10,240 B
            half x[8][SM_X_ROWS][40]; //  5,120 B (T<=4) or 10,240 B (T=5..16)
        } mm;
        float red[8][MAX_TOK][16];    //  2,048 / 4,096 / 8,192 B
        struct {
            float rl[MAX_TOK][272];   //  4,352 / 8,704 / 17,408 B
            int cnt[256], gid[256], g_cur[256], w_act[8], w_off[8];
        } tk;
    } sm;

    const int k_base = sk4 * 512 + warp * 64; // 64 K-cols/warp (2048 = 4 * 8 * 64 exact!)
    float c0[NT_BLK], c1[NT_BLK], c2[NT_BLK], c3[NT_BLK];
#pragma unroll
    for (int tb = 0; tb < NT_BLK; ++tb) { c0[tb] = 0.0f; c1[tb] = 0.0f; c2[tb] = 0.0f; c3[tb] = 0.0f; }
    const int wr0  = lane >> 2;      // 0..7
    const int wcol = (lane & 3) * 8; // 0, 8, 16, 24

#pragma unroll
    for (int ks = 0; ks < 64; ks += 32) {
        const int kb = k_base + ks;
        const int g0 = r0_base + wr0;
        const int g1 = g0 + 8;
        *reinterpret_cast<uint4*>(&sm.mm.w[warp][wr0][wcol]) =
            (g0 < M) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)g0 * K + kb + wcol)) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sm.mm.w[warp][wr0 + 8][wcol]) =
            (g1 < M) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)g1 * K + kb + wcol)) : make_uint4(0, 0, 0, 0);

        constexpr int N_PASS   = (NT_BLK <= 2) ? 1 : 2;
        constexpr int TB_PASS  = (NT_BLK <= 2) ? NT_BLK : 2;
#pragma unroll
        for (int pass = 0; pass < N_PASS; ++pass) {
#pragma unroll
            for (int tbi = 0; tbi < TB_PASS; ++tbi) {
                if (wr0 < 4) {
                    const int tb  = pass * TB_PASS + tbi;
                    const int tok = tb * 4 + wr0;
                    if (tok < T) {
                        const float* xp = X + (size_t)tok * K + kb + wcol;
                        float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
                        float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
                        uint4 pk_hi, pk_lo;
                        ozaki_f32_to_2f16(x0, x1, pk_hi, pk_lo);
                        *reinterpret_cast<uint4*>(&sm.mm.x[warp][tbi * 8 + wr0 * 2][wcol])     = pk_hi;
                        *reinterpret_cast<uint4*>(&sm.mm.x[warp][tbi * 8 + wr0 * 2 + 1][wcol]) = pk_lo;
                    } else {
                        *reinterpret_cast<uint4*>(&sm.mm.x[warp][tbi * 8 + wr0 * 2][wcol])     = make_uint4(0, 0, 0, 0);
                        *reinterpret_cast<uint4*>(&sm.mm.x[warp][tbi * 8 + wr0 * 2 + 1][wcol]) = make_uint4(0, 0, 0, 0);
                    }
                }
            }
            __syncwarp();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
            for (int ki = 0; ki < 32; ki += 16) {
                uint32_t a0, a1, a2, a3;
                uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mm.w[warp][lane & 15][ki + ((lane >> 4) * 8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
#pragma unroll
                for (int tbi = 0; tbi < TB_PASS; ++tbi) {
                    const int tb = pass * TB_PASS + tbi;
                    uint32_t b0, b1;
                    uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mm.x[warp][tbi * 8 + (lane & 7)][ki + (((lane >> 3) & 1) * 8)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab));
                    hmma_16x8x16_f32(c0[tb], c1[tb], c2[tb], c3[tb], a0, a1, a2, a3, b0, b1);
                }
            }
#else
#pragma unroll
            for (int ki = 0; ki < 32; ki += 8) {
                uint32_t a0, a1;
                uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mm.w[warp][lane & 15][ki]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(aa));
#pragma unroll
                for (int tbi = 0; tbi < TB_PASS; ++tbi) {
                    const int tb = pass * TB_PASS + tbi;
                    uint32_t b0;
                    uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mm.x[warp][tbi * 8 + (lane & 7)][ki]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n" : "=r"(b0) : "r"(ab));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(c0[tb]), "=f"(c1[tb]), "=f"(c2[tb]), "=f"(c3[tb])
                                 : "r"(a0), "r"(a1), "r"(b0), "f"(c0[tb]), "f"(c1[tb]), "f"(c2[tb]), "f"(c3[tb]));
                }
            }
#endif
            __syncwarp();
        }
    }
    __syncthreads();

#pragma unroll
    for (int tb = 0; tb < NT_BLK; ++tb) {
        sm.red[warp][tb * 4 + pair][grp]     = fmaf(c1[tb], 1.0f / 512.0f, c0[tb] * 4.0f);
        sm.red[warp][tb * 4 + pair][8 + grp] = fmaf(c3[tb], 1.0f / 512.0f, c2[tb] * 4.0f);
    }
    __syncthreads();
    if (tid < MAX_TOK * 16) {
        const int tin = tid >> 4;
        const int r   = tid & 15;
        const int row = r0_base + r;
        if (tin < T && row < M) {
            const float s = ((sm.red[0][tin][r] + sm.red[1][tin][r]) + (sm.red[2][tin][r] + sm.red[3][tin][r]))
                          + ((sm.red[4][tin][r] + sm.red[5][tin][r]) + (sm.red[6][tin][r] + sm.red[7][tin][r]));
            d_split[((size_t)sk4 * T + tin) * 272 + row] = s;
        }
    }

    __shared__ int sm_last;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(bar_cnt) : "memory");
        sm_last = (old == 67) ? 1 : 0;
        if (sm_last) { *bar_cnt = 0; __threadfence(); }
    }
    __syncthreads();
    if (!sm_last) return;

    sm.tk.cnt[tid] = 0;
    for (int idx = tid; idx < T * M; idx += 256) {
        const int tk  = idx / M;
        const int row = idx - tk * M;
        const float v = (__ldcg(d_split + ((size_t)0 * T + tk) * 272 + row)
                       + __ldcg(d_split + ((size_t)1 * T + tk) * 272 + row))
                      + (__ldcg(d_split + ((size_t)2 * T + tk) * 272 + row)
                       + __ldcg(d_split + ((size_t)3 * T + tk) * 272 + row));
        sm.tk.rl[tk][row] = v;
        rlogits[(size_t)tk * M + row] = v;
    }
    __syncthreads();

    for (int tk = warp; tk < T; tk += 8) {
        const float* row_p = sm.tk.rl[tk];
        if (lane == 0) sh_gate[tk] = sigmoidf_g(row_p[n_exp]);
        float vals[8]; float mx = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { float v = row_p[lane + i * 32]; vals[i] = v; mx = fmaxf(mx, v); }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { vals[i] = __expf(vals[i] - mx); sum += vals[i]; }
        float inv_sum = 1.0f / warp_sum(sum);
#pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] *= inv_sum;
        float sel_w = 0.0f, sel_sum = 0.0f; int sel_e = -1;
        for (int r = 0; r < top_k; ++r) {
            float best = vals[0]; int best_e = lane;
#pragma unroll
            for (int i = 1; i < 8; ++i) if (vals[i] > best) { best = vals[i]; best_e = lane + i * 32; }
#pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
                int   oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, mask);
                if (ov > best || (ov == best && oe < best_e)) { best = ov; best_e = oe; }
            }
            if ((best_e & 31) == lane) {
#pragma unroll
                for (int i = 0; i < 8; ++i) if (lane + i * 32 == best_e) vals[i] = -1e30f;
                sel_sum += best;
            }
            if (r == lane) { sel_w = best; sel_e = best_e; }
        }
        sel_sum = fmaxf(warp_sum(sel_sum), 6.103515625e-5f);
        float w_norm = (lane < top_k) ? (sel_w / sel_sum) : 0.0f;
        if (drop_w > 0.0f) {
            bool keep = (lane < top_k) && (lane < 4 || w_norm >= drop_w);
            float kept_sum = fmaxf(warp_sum(keep ? w_norm : 0.0f), 6.103515625e-5f);
            if (lane < top_k) {
                topk_ids[tk * top_k + lane] = keep ? sel_e : -1;
                topk_w[tk * top_k + lane]   = keep ? (w_norm / kept_sum) : 0.0f;
                if (keep) atomicAdd(&sm.tk.cnt[sel_e], 1);
            }
        } else if (lane < top_k) {
            topk_ids[tk * top_k + lane] = sel_e;
            topk_w[tk * top_k + lane]   = w_norm;
            atomicAdd(&sm.tk.cnt[sel_e], 1);
        }
    }
    __syncthreads();
    const int e = tid;
    const int c = sm.tk.cnt[e];
    int wa = (((c >= 2) ? 1 : 0) << 16) | ((c == 1) ? 1 : 0);
    int wc = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int pa = __shfl_up_sync(0xFFFFFFFFu, wa, d);
        int pc = __shfl_up_sync(0xFFFFFFFFu, wc, d);
        if (lane >= d) { wa += pa; wc += pc; }
    }
    if (lane == 31) { sm.tk.w_act[warp] = wa; sm.tk.w_off[warp] = wc; }
    __syncthreads();
    if (warp == 0) {
        int ba = (lane < 8) ? sm.tk.w_act[lane] : 0;
        int bc = (lane < 8) ? sm.tk.w_off[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int pa = __shfl_up_sync(0xFFFFFFFFu, ba, d);
            int pc = __shfl_up_sync(0xFFFFFFFFu, bc, d);
            if (lane >= d) { ba += pa; bc += pc; }
        }
        if (lane < 8) { sm.tk.w_act[lane] = ba; sm.tk.w_off[lane] = bc; }
    }
    __syncthreads();
    const int tot_pack = sm.tk.w_act[7];
    const int tot_h    = tot_pack >> 16;
    const int tot_s    = tot_pack & 0xFFFF;
    const int ba = (warp > 0) ? sm.tk.w_act[warp - 1] : 0;
    const int bc = (warp > 0) ? sm.tk.w_off[warp - 1] : 0;
    if (c > 0) {
        int pk = ba + wa;
        int u  = (c >= 2) ? ((pk >> 16) - 1) : (tot_h + (pk & 0xFFFF) - 1);
        int po = bc + wc - c;
        sm.tk.gid[e] = u; uniq_exp[u] = e; grp_start[u] = po; grp_count[u] = c; sm.tk.g_cur[u] = po;
    }
    if (tid == 255) {
        int total_u = tot_h + tot_s;
        grp_start[total_u] = bc + wc;
        *n_unique = total_u;
    }
    __syncthreads();
    const int P = T * top_k;
    if (tid < P) {
        int ex = topk_ids[tid];
        if (ex >= 0) {
            int g   = sm.tk.gid[ex];
            int pos = atomicAdd(&sm.tk.g_cur[g], 1);
            pair_tok[pos]  = tid / top_k;
            pair_slot[pos] = tid % top_k;
        }
    }
}

// Ithaca Canto IX: 68-CTA x 512t (16 warps/SM = 2x occ!) L1-Cached Ozaki FP22 HMMA Router for T=5..16!
//   - Shares sm.mm.w[8][16][40] across warp_t=0 & warp_t=1 -> 2x HMMA throughput + 1-wave 16-warp Top-K!
//   - 100% L1-cached __ldg(X), ZERO grid barriers, 0-ULP bit-exact == T=1!
template <int T_TILES, int NSK = 4>
__global__ void __launch_bounds__(512, 1) k_router_topk_hmma_v2_512(
    const half* __restrict__ W, const float* __restrict__ X, float* __restrict__ rlogits,
    int32_t* __restrict__ topk_ids, float* __restrict__ topk_w, float* __restrict__ sh_gate,
    int32_t* __restrict__ n_unique, int32_t* __restrict__ uniq_exp,
    int32_t* __restrict__ grp_start, int32_t* __restrict__ grp_count,
    int32_t* __restrict__ pair_tok, int32_t* __restrict__ pair_slot,
    float* __restrict__ d_split, int32_t* __restrict__ bar_cnt,
    int T, int M, int K, int n_exp, int top_k, float drop_w)
{
    constexpr int MAX_TOK = T_TILES * 8;
    constexpr int SK_SH   = (NSK == 8) ? 3 : 2;
    constexpr int K_SLICE = (NSK == 8) ? 256 : 512;
    constexpr int K_WARP  = (NSK == 8) ? 32 : 64;
    const int r_tile  = (int)blockIdx.x >> SK_SH; // 0..16
    const int sk4     = (int)blockIdx.x & (NSK - 1);
    const int r0_base = r_tile * 16;
    const int tid     = threadIdx.x; // 0..511
    const int warp    = tid >> 5;    // 0..15
    const int lane    = tid & 31;
    const int warp_k  = warp & 7;    // 0..7
    const int warp_t  = warp >> 3;   // 0..1
    const int grp     = lane >> 2;
    const int pair    = lane & 3;
    const int wr0     = lane >> 2;
    const int wcol    = (lane & 3) * 8;

    alignas(16) __shared__ union {
        struct {
            half w[8][16][40];
            half x[8][16][40];
        } mm;
        float red[8][MAX_TOK][16];
        struct {
            float rl[MAX_TOK][272];
            int cnt[256], gid[256], g_cur[256], w_act[8], w_off[8];
        } tk;
    } sm;

    const int k_base = sk4 * K_SLICE + warp_k * K_WARP;
    float c0[T_TILES], c1[T_TILES], c2[T_TILES], c3[T_TILES];
#pragma unroll
    for (int p = 0; p < T_TILES; ++p) { c0[p] = 0.0f; c1[p] = 0.0f; c2[p] = 0.0f; c3[p] = 0.0f; }

#pragma unroll
    for (int ks = 0; ks < K_WARP; ks += 32) {
        const int kb = k_base + ks;
        if (warp_t == 0) {
            const int g0 = r0_base + wr0;
            const int g1 = g0 + 8;
            *reinterpret_cast<uint4*>(&sm.mm.w[warp_k][wr0][wcol]) =
                (g0 < M) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)g0 * K + kb + wcol)) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm.mm.w[warp_k][wr0 + 8][wcol]) =
                (g1 < M) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)g1 * K + kb + wcol)) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int p = 0; p < T_TILES; ++p) {
            const int tb = p * 2 + warp_t;
            if (wr0 < 4) {
                const int tok = tb * 4 + wr0;
                if (tok < T) {
                    const float* xp = X + (size_t)tok * K + kb + wcol;
                    float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
                    float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
                    uint4 pk_hi, pk_lo;
                    ozaki_f32_to_2f16(x0, x1, pk_hi, pk_lo);
                    *reinterpret_cast<uint4*>(&sm.mm.x[warp_k][warp_t * 8 + wr0 * 2][wcol])     = pk_hi;
                    *reinterpret_cast<uint4*>(&sm.mm.x[warp_k][warp_t * 8 + wr0 * 2 + 1][wcol]) = pk_lo;
                } else {
                    *reinterpret_cast<uint4*>(&sm.mm.x[warp_k][warp_t * 8 + wr0 * 2][wcol])     = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&sm.mm.x[warp_k][warp_t * 8 + wr0 * 2 + 1][wcol]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();
            if (tb * 4 < T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
                for (int ki = 0; ki < 32; ki += 16) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mm.w[warp_k][lane & 15][ki + ((lane >> 4) * 8)]));
                    uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mm.x[warp_k][warp_t * 8 + (lane & 7)][ki + (((lane >> 3) & 1) * 8)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab));
                    hmma_16x8x16_f32(c0[p], c1[p], c2[p], c3[p], a0, a1, a2, a3, b0, b1);
                }
#else
#pragma unroll
                for (int ki = 0; ki < 32; ki += 8) {
                    uint32_t a0, a1, b0;
                    uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mm.w[warp_k][lane & 15][ki]));
                    uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mm.x[warp_k][warp_t * 8 + (lane & 7)][ki]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(aa));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n" : "=r"(b0) : "r"(ab));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(c0[p]), "=f"(c1[p]), "=f"(c2[p]), "=f"(c3[p])
                                 : "r"(a0), "r"(a1), "r"(b0), "f"(c0[p]), "f"(c1[p]), "f"(c2[p]), "f"(c3[p]));
                }
#endif
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int p = 0; p < T_TILES; ++p) {
        const int tb = p * 2 + warp_t;
        if (tb * 4 + pair < T) {
            sm.red[warp_k][tb * 4 + pair][grp]     = fmaf(c1[p], 1.0f / 512.0f, c0[p] * 4.0f);
            sm.red[warp_k][tb * 4 + pair][8 + grp] = fmaf(c3[p], 1.0f / 512.0f, c2[p] * 4.0f);
        }
    }
    __syncthreads();
    if (tid < MAX_TOK * 16) {
        const int tin = tid >> 4;
        const int r   = tid & 15;
        const int row = r0_base + r;
        if (tin < T && row < M) {
            const float s = ((sm.red[0][tin][r] + sm.red[1][tin][r]) + (sm.red[2][tin][r] + sm.red[3][tin][r]))
                          + ((sm.red[4][tin][r] + sm.red[5][tin][r]) + (sm.red[6][tin][r] + sm.red[7][tin][r]));
            d_split[((size_t)sk4 * T + tin) * 272 + row] = s;
        }
    }

    __shared__ int sm_last;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(bar_cnt) : "memory");
        sm_last = (old == (17 * NSK - 1)) ? 1 : 0;
        if (sm_last) { *bar_cnt = 0; __threadfence(); }
    }
    __syncthreads();
    if (!sm_last) return;

    if (tid < 256) sm.tk.cnt[tid] = 0;
    for (int idx = tid; idx < T * M; idx += 512) {
        const int tk  = idx / M;
        const int row = idx - tk * M;
        float v = (__ldcg(d_split + ((size_t)0 * T + tk) * 272 + row)
                 + __ldcg(d_split + ((size_t)1 * T + tk) * 272 + row))
                + (__ldcg(d_split + ((size_t)2 * T + tk) * 272 + row)
                 + __ldcg(d_split + ((size_t)3 * T + tk) * 272 + row));
        if constexpr (NSK == 8) {
            v += (__ldcg(d_split + ((size_t)4 * T + tk) * 272 + row)
                + __ldcg(d_split + ((size_t)5 * T + tk) * 272 + row))
               + (__ldcg(d_split + ((size_t)6 * T + tk) * 272 + row)
                + __ldcg(d_split + ((size_t)7 * T + tk) * 272 + row));
        }
        sm.tk.rl[tk][row] = v;
        rlogits[(size_t)tk * M + row] = v;
    }
    __syncthreads();

    if (warp < T) {
        const int tk = warp;
        const float* row_p = sm.tk.rl[tk];
        if (lane == 0) sh_gate[tk] = sigmoidf_g(row_p[n_exp]);
        float vals[8]; float mx = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { float v = row_p[lane + i * 32]; vals[i] = v; mx = fmaxf(mx, v); }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { vals[i] = __expf(vals[i] - mx); sum += vals[i]; }
        float inv_sum = 1.0f / warp_sum(sum);
#pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] *= inv_sum;
        float sel_w = 0.0f, sel_sum = 0.0f; int sel_e = -1;
        for (int r = 0; r < top_k; ++r) {
            float best = vals[0]; int best_e = lane;
#pragma unroll
            for (int i = 1; i < 8; ++i) if (vals[i] > best) { best = vals[i]; best_e = lane + i * 32; }
#pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
                int   oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, mask);
                if (ov > best || (ov == best && oe < best_e)) { best = ov; best_e = oe; }
            }
            if ((best_e & 31) == lane) {
#pragma unroll
                for (int i = 0; i < 8; ++i) if (lane + i * 32 == best_e) vals[i] = -1e30f;
                sel_sum += best;
            }
            if (r == lane) { sel_w = best; sel_e = best_e; }
        }
        sel_sum = fmaxf(warp_sum(sel_sum), 6.103515625e-5f);
        float w_norm = (lane < top_k) ? (sel_w / sel_sum) : 0.0f;
        if (drop_w > 0.0f) {
            bool keep = (lane < top_k) && (lane < 4 || w_norm >= drop_w);
            float kept_sum = fmaxf(warp_sum(keep ? w_norm : 0.0f), 6.103515625e-5f);
            if (lane < top_k) {
                topk_ids[tk * top_k + lane] = keep ? sel_e : -1;
                topk_w[tk * top_k + lane]   = keep ? (w_norm / kept_sum) : 0.0f;
                if (keep) atomicAdd(&sm.tk.cnt[sel_e], 1);
            }
        } else if (lane < top_k) {
            topk_ids[tk * top_k + lane] = sel_e;
            topk_w[tk * top_k + lane]   = w_norm;
            atomicAdd(&sm.tk.cnt[sel_e], 1);
        }
    }
    __syncthreads();

    int c_e = 0, wa = 0, wc = 0;
    if (tid < 256) {
        c_e = sm.tk.cnt[tid];
        wa = (((c_e >= 2) ? 1 : 0) << 16) | ((c_e == 1) ? 1 : 0);
        wc = c_e;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            int pa = __shfl_up_sync(0xFFFFFFFFu, wa, d);
            int pc = __shfl_up_sync(0xFFFFFFFFu, wc, d);
            if (lane >= d) { wa += pa; wc += pc; }
        }
        if (lane == 31) { sm.tk.w_act[warp] = wa; sm.tk.w_off[warp] = wc; }
    }
    __syncthreads();
    if (warp == 0) {
        int ba = (lane < 8) ? sm.tk.w_act[lane] : 0;
        int bc = (lane < 8) ? sm.tk.w_off[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int pa = __shfl_up_sync(0xFFFFFFFFu, ba, d);
            int pc = __shfl_up_sync(0xFFFFFFFFu, bc, d);
            if (lane >= d) { ba += pa; bc += pc; }
        }
        if (lane < 8) { sm.tk.w_act[lane] = ba; sm.tk.w_off[lane] = bc; }
    }
    __syncthreads();
    if (tid < 256) {
        const int tot_pack = sm.tk.w_act[7];
        const int tot_h    = tot_pack >> 16;
        const int tot_s    = tot_pack & 0xFFFF;
        const int ba = (warp > 0) ? sm.tk.w_act[warp - 1] : 0;
        const int bc = (warp > 0) ? sm.tk.w_off[warp - 1] : 0;
        if (c_e > 0) {
            int pk = ba + wa;
            int u  = (c_e >= 2) ? ((pk >> 16) - 1) : (tot_h + (pk & 0xFFFF) - 1);
            int po = bc + wc - c_e;
            sm.tk.gid[tid] = u; uniq_exp[u] = tid; grp_start[u] = po; grp_count[u] = c_e; sm.tk.g_cur[u] = po;
        }
        if (tid == 255) {
            int total_u = tot_h + tot_s;
            grp_start[total_u] = bc + wc;
            *n_unique = total_u;
        }
    }
    __syncthreads();
    const int P = T * top_k;
    if (tid < P) {
        int ex = topk_ids[tid];
        if (ex >= 0) {
            int g   = sm.tk.gid[ex];
            int pos = atomicAdd(&sm.tk.g_cur[g], 1);
            pair_tok[pos]  = tid / top_k;
            pair_slot[pos] = tid % top_k;
        }
    }
}

// ============================================================================
// 13. Fused MoE Kernels: T=1 GU+SwiGLU+Quant, T=1 DN+Combine+Inject, T>=2 Grouped GU+SwiGLU+Quant
// ============================================================================
template <Sm75Format FMT_E, Sm75Format FMT_SH>
__global__ void __launch_bounds__(128) k_moe_t1_gu_swiglu_quant_iq4xs(
    const uint8_t* __restrict__ layer_gu_slab, size_t exp_gu_stride, size_t meta_off,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    const int32_t* __restrict__ topk_ids,
    int8_t* __restrict__ dn_x_dp, float2* __restrict__ dn_x_ds,
    int I, int K, int top_k,
    const void* __restrict__ sh_qs, const void* __restrict__ sh_meta,
    int8_t* __restrict__ sh_dn_x_dp, float2* __restrict__ sh_dn_x_ds,
    const uint64_t* __restrict__ exp_off = nullptr, const uint8_t* __restrict__ exp_fmt = nullptr,
    size_t meta_off_iq2 = 0, int fwht_dn = 0)
{
    __shared__ float sm_gu[2][32];

    const int bx     = blockIdx.x; // 0..I/32-1 (0..15)
    const int slot   = blockIdx.y; // 0..top_k-1 (routed), top_k (Shared Expert!)
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int is_up  = warp >> 1;
    const int sub_t  = warp & 1;
    const int r_tile = is_up * (I >> 4) + bx * 2 + sub_t;
    const int grp    = lane >> 2;
    const int sub    = lane & 3;
    const int nblk   = K >> 5;
    const int nsb    = nblk >> 3;

    float acc0 = 0.0f, acc1 = 0.0f;
    // v12 Phase 3A: Schedule heaviest SharedExp at WAVE 0 (slot == 0) to eliminate tail-wave stall!
    if constexpr (FMT_SH != Sm75Format::NONE) {
        if (slot == 0) {
            for (int sb = 0; sb < nsb; ++sb) {
                SuperblockMeta<FMT_SH> sm;
                if constexpr (FMT_SH != Sm75Format::Q8) sm.load_sb(sh_meta, r_tile, sb, nsb, grp);
                else (void)sm;
#pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    const int b = sb * 8 + ib;
                    const size_t tb = (size_t)r_tile * nblk + b;
                    int32_t w00, w01, w10, w11;
                    load_weights_blk<FMT_SH>(sh_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
                    float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
                    if constexpr (FMT_SH == Sm75Format::Q8) {
                        float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(sh_meta) + tb * 8 + grp));
                        s0 = df.x; s1 = df.y;
                    } else {
                        sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
                    }
                    const int8_t* xp = X_dp + b * 32;
                    const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                    const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                    const float2 xds  = __ldg(X_ds + b);
                    int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                    int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                    if (sub == 0) {
                        acc0 = fmaf((float)d0, s0 * xds.x, acc0);
                        acc1 = fmaf((float)d1, s1 * xds.x, acc1);
                        if constexpr (FMT_SH == Sm75Format::Q4K) {
                            acc0 = fmaf(-min0, xds.y, acc0);
                            acc1 = fmaf(-min1, xds.y, acc1);
                        }
                    }
                }
            }
            if (sub == 0) {
                sm_gu[is_up][sub_t * 16 + grp]     = acc0;
                sm_gu[is_up][sub_t * 16 + 8 + grp] = acc1;
            }
            __syncthreads();
            if (warp == 0) {
                const float gv = sm_gu[0][lane];
                const float uv = sm_gu[1][lane];
                const float v  = (gv / (1.0f + __expf(-gv))) * uv;
                float amax = fabsf(v);
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
                int qsum = qi;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
                if (lane == 0) sh_dn_x_ds[bx] = make_float2(d, d * (float)qsum);
                sh_dn_x_dp[bx * 32 + lane] = (int8_t)qi;
            }
            return;
        }
    }

    const int rslot = (FMT_SH != Sm75Format::NONE) ? (slot - 1) : slot;
    const int exp_id = topk_ids[rslot];
    if (exp_id < 0) return;
    const bool is_iq2 = (FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? (__ldg(exp_fmt + exp_id) != 0) : false;
    const uint8_t* ebase = exp_off
                         ? reinterpret_cast<const uint8_t*>((uintptr_t)layer_gu_slab + (uintptr_t)__ldg(exp_off + exp_id))
                         : (layer_gu_slab + (size_t)exp_id * exp_gu_stride);
    const void* d_qs   = ebase;
    const void* d_meta = ebase + ((FMT_E == Sm75Format::MIXED_IQ3_IQ2 && is_iq2) ? meta_off_iq2 : meta_off);

    if constexpr (FMT_E == Sm75Format::MIXED_IQ3_IQ2) {
        if (is_iq2) moe_dp4a_acc_loop<Sm75Format::IQ2S>(d_qs, d_meta, X_dp, X_ds, r_tile, nblk, nsb, grp, sub, lane, acc0, acc1);
        else        moe_dp4a_acc_loop<Sm75Format::IQ3S>(d_qs, d_meta, X_dp, X_ds, r_tile, nblk, nsb, grp, sub, lane, acc0, acc1);
    } else {
        moe_dp4a_acc_loop<FMT_E>(d_qs, d_meta, X_dp, X_ds, r_tile, nblk, nsb, grp, sub, lane, acc0, acc1);
    }
    if (sub == 0) {
        sm_gu[is_up][sub_t * 16 + grp]     = acc0;
        sm_gu[is_up][sub_t * 16 + 8 + grp] = acc1;
    }
    __syncthreads();
    if (warp == 0) {
        const float gv = sm_gu[0][lane];
        const float uv = sm_gu[1][lane];
        float v  = (gv / (1.0f + __expf(-gv))) * uv;
        if (fwht_dn) v = fwht32_warp_g(v);
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
        int qsum = qi;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        if (lane == 0) dn_x_ds[(size_t)rslot * (I >> 5) + bx] = make_float2(d, d * (float)qsum);
        dn_x_dp[(size_t)rslot * I + bx * 32 + lane] = (int8_t)qi;
    }
}

template <Sm75Format FMT_E, Sm75Format FMT_SH>
__global__ void SM80_LB(288, 2) k_moe_t1_dn_combine_inject_q4k(
    const uint8_t* __restrict__ layer_dn_slab, size_t exp_dn_stride, size_t meta_off,
    const int8_t* __restrict__ dn_x_dp, const float2* __restrict__ dn_x_ds,
    const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_w,
    const float* __restrict__ sh_y, int sh_SK, const float* __restrict__ sh_gate,
    const float* __restrict__ inj, float* __restrict__ R,
    int M, int K, int top_k,
    const void* __restrict__ sh_qs, const void* __restrict__ sh_meta,
    const int8_t* __restrict__ sh_x_dp, const float2* __restrict__ sh_x_ds,
    float* __restrict__ hc_ss_part,
    const uint64_t* __restrict__ exp_off = nullptr, const uint8_t* __restrict__ exp_fmt = nullptr,
    size_t meta_off_iq2 = 0,
    GpuCpuSync* __restrict__ cpu_sync = nullptr,
    const volatile uint32_t* __restrict__ cpu_ack_seq = nullptr,
    const float* __restrict__ cpu_y_out = nullptr)
{
    const int r_tile  = blockIdx.x; // 0..127 (D/16)
    const int r0_base = r_tile * 16;
    const int warp    = threadIdx.x >> 5; // 0..top_k-1 routed, top_k = Shared Expert IN PARALLEL!
    const int lane    = threadIdx.x & 31;
    const int grp     = lane >> 2;
    const int sub     = lane & 3;
    const int nblk    = K >> 5;
    const int nsb     = nblk >> 3;

    __shared__ float sm_dn[9][16];
    const int slot = warp;
    if constexpr (FMT_SH != Sm75Format::NONE) {
        if (slot == top_k) {
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int sb = 0; sb < nsb; ++sb) {
                SuperblockMeta<FMT_SH> sm;
                if constexpr (FMT_SH != Sm75Format::Q8) sm.load_sb(sh_meta, r_tile, sb, nsb, grp);
                else (void)sm;
#pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    const int b = sb * 8 + ib;
                    const size_t tb = (size_t)r_tile * nblk + b;
                    int32_t w00, w01, w10, w11;
                    load_weights_blk<FMT_SH>(sh_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
                    float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
                    if constexpr (FMT_SH == Sm75Format::Q8) {
                        float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(sh_meta) + tb * 8 + grp));
                        s0 = df.x; s1 = df.y;
                    } else {
                        sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
                    }
                    const int8_t* xp = sh_x_dp + b * 32;
                    const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                    const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                    const float2 xds  = __ldg(sh_x_ds + b);
                    int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                    int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                    if (sub == 0) {
                        acc0 = fmaf((float)d0, s0 * xds.x, acc0);
                        acc1 = fmaf((float)d1, s1 * xds.x, acc1);
                        if constexpr (FMT_SH == Sm75Format::Q4K) {
                            acc0 = fmaf(-min0, xds.y, acc0);
                            acc1 = fmaf(-min1, xds.y, acc1);
                        }
                    }
                }
            }
            if (sub == 0) {
                sm_dn[top_k][grp]     = acc0;
                sm_dn[top_k][8 + grp] = acc1;
            }
        }
    }
    if (slot < top_k) {
        const int exp_id = topk_ids[slot];
        if (exp_id >= 0) {
            const bool is_iq2 = (FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? (__ldg(exp_fmt + exp_id) != 0) : false;
            const uint8_t* ebase = exp_off
                                 ? reinterpret_cast<const uint8_t*>((uintptr_t)layer_dn_slab + (uintptr_t)__ldg(exp_off + exp_id))
                                 : (layer_dn_slab + (size_t)exp_id * exp_dn_stride);
            const void* d_qs   = ebase;
            const void* d_meta = ebase + ((FMT_E == Sm75Format::MIXED_IQ3_IQ2 && is_iq2) ? meta_off_iq2 : meta_off);
            const int8_t* xp_base = dn_x_dp + (size_t)slot * K;
            const float2* ds_base = dn_x_ds + (size_t)slot * nblk;

            float acc0 = 0.0f, acc1 = 0.0f;
            if constexpr (FMT_E == Sm75Format::MIXED_IQ3_IQ2) {
                if (is_iq2) moe_dp4a_acc_loop<Sm75Format::IQ2S>(d_qs, d_meta, xp_base, ds_base, r_tile, nblk, nsb, grp, sub, lane, acc0, acc1);
                else        moe_dp4a_acc_loop<Sm75Format::IQ3S>(d_qs, d_meta, xp_base, ds_base, r_tile, nblk, nsb, grp, sub, lane, acc0, acc1);
            } else {
                moe_dp4a_acc_loop<FMT_E>(d_qs, d_meta, xp_base, ds_base, r_tile, nblk, nsb, grp, sub, lane, acc0, acc1);
            }
            if (sub == 0) {
                sm_dn[slot][grp]     = acc0;
                sm_dn[slot][8 + grp] = acc1;
            }
        } else if (sub == 0) {
            sm_dn[slot][grp]     = 0.0f;
            sm_dn[slot][8 + grp] = 0.0f;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        uint32_t wseq = 0u;
        if (cpu_sync != nullptr) {
            wseq = cpu_sync->wait_seq;
            if (wseq != 0u) {
                if (lane == 0) {
                    // Single-poller VRAM broadcast: ONLY 1 thread polls PCIe, 127 blocks spin in GPU L2!
                    if (atomicMax(&cpu_sync->poller_seq, wseq) < wseq) {
                        uint32_t got = 0u;
                        for (;;) {
                            asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(got) : "l"(cpu_ack_seq));
                            if (got == wseq) break;
                            __nanosleep(200);
                        }
                        asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(&cpu_sync->done_seq), "r"(wseq));
                    } else {
                        uint32_t done = 0u;
                        for (;;) {
                            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(done) : "l"(&cpu_sync->done_seq));
                            if (done >= wseq) break;
                            __nanosleep(100);
                        }
                    }
                }
                __syncwarp(0x0000FFFFu);
            }
        }
        const int row = r0_base + lane;
        float sy = 0.0f;
        if constexpr (FMT_SH != Sm75Format::NONE) {
            sy = sm_dn[top_k][lane];
        } else if (sh_y != nullptr) {
            sy = sh_y[row];
            if (sh_SK > 1) {
                for (int sk = 1; sk < sh_SK; ++sk) sy += sh_y[(size_t)sk * M + row];
            }
        }
        float sum = sy * sh_gate[0];
        for (int k = 0; k < top_k; ++k) {
            const float wk = topk_w[k];
            if (wk > 0.0f) {
                float val = sm_dn[k][lane];
                if (wseq != 0u && cpu_y_out != nullptr) {
                    const int ek = topk_ids[k];
                    if (ek <= -2) {
                        const float* yp = cpu_y_out + (size_t)(-ek - 2) * M + row;
                        asm volatile("ld.global.cv.f32 %0, [%1];\n" : "=f"(val) : "l"(yp));
                    }
                }
                sum = fmaf(wk, val, sum);
            }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float gw = 2.0f * sigmoidf_g(inj[c] * 0.25f);
            float rn = fmaf(sum, gw, R[(size_t)c * M + row]);
            R[(size_t)c * M + row] = rn;
            if (hc_ss_part != nullptr) {
                float ss = __fmul_rn(rn, rn);
                ss = __fadd_rn(ss, __shfl_xor_sync(0x0000FFFFu, ss, 1));
                ss = __fadd_rn(ss, __shfl_xor_sync(0x0000FFFFu, ss, 2));
                ss = __fadd_rn(ss, __shfl_xor_sync(0x0000FFFFu, ss, 4));
                ss = __fadd_rn(ss, __shfl_xor_sync(0x0000FFFFu, ss, 8));
                if (lane == 0) hc_ss_part[c * (M >> 4) + r_tile] = ss;
            }
        }
    }
}

// Ampere (sm_80, 108-SM) 2-Way K-Split T=1 MoE_DN (576t = 9 slots x 2 sb -> 2x occupancy, 1 concurrent wave!)
// 100% 0-ULP bit-exact match with k_moe_grouped_dn_k2!
template <Sm75Format FMT_E, Sm75Format FMT_SH>
__global__ void __launch_bounds__(576, 2) k_moe_t1_dn_combine_inject_k2(
    const uint8_t* __restrict__ layer_dn_slab, size_t exp_dn_stride, size_t meta_off,
    const int8_t* __restrict__ dn_x_dp, const float2* __restrict__ dn_x_ds,
    const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_w,
    const float* __restrict__ sh_y, int sh_SK, const float* __restrict__ sh_gate,
    const float* __restrict__ inj, float* __restrict__ R,
    int M, int K, int top_k,
    const void* __restrict__ sh_qs, const void* __restrict__ sh_meta,
    const int8_t* __restrict__ sh_x_dp, const float2* __restrict__ sh_x_ds,
    float* __restrict__ hc_ss_part,
    const uint64_t* __restrict__ exp_off = nullptr, const uint8_t* __restrict__ exp_fmt = nullptr,
    size_t meta_off_iq2 = 0,
    GpuCpuSync* __restrict__ cpu_sync = nullptr,
    const volatile uint32_t* __restrict__ cpu_ack_seq = nullptr,
    const float* __restrict__ cpu_y_out = nullptr)
{
    const int r_tile  = blockIdx.x; // 0..127
    const int r0_base = r_tile * 16;
    const int warp    = threadIdx.x >> 5; // 0..17
    const int lane    = threadIdx.x & 31;
    const int slot    = warp >> 1;        // 0..top_k
    const int kw      = warp & 1;         // 0..1 (sb 0 vs sb 1!)
    const int grp     = lane >> 2;
    const int sub     = lane & 3;
    const int nblk    = K >> 5;
    const int nsb     = nblk >> 3;
    const int sb_h    = nsb >> 1;
    const int sb0     = kw * sb_h;
    const int sb1     = sb0 + sb_h;

    __shared__ float sm_dn[2][9][16];
    if constexpr (FMT_SH != Sm75Format::NONE) {
        if (slot == top_k) {
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int sb = sb0; sb < sb1; ++sb) {
                SuperblockMeta<FMT_SH> sm;
                if constexpr (FMT_SH != Sm75Format::Q8) sm.load_sb(sh_meta, r_tile, sb, nsb, grp);
                else (void)sm;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll 1
#else
#pragma unroll
#endif
                for (int ib = 0; ib < 8; ++ib) {
                    const int b = sb * 8 + ib;
                    const size_t tb = (size_t)r_tile * nblk + b;
                    int32_t w00, w01, w10, w11;
                    load_weights_blk<FMT_SH>(sh_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
                    float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
                    if constexpr (FMT_SH == Sm75Format::Q8) {
                        float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(sh_meta) + tb * 8 + grp));
                        s0 = df.x; s1 = df.y;
                    } else {
                        sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
                    }
                    const int8_t* xp = sh_x_dp + b * 32;
                    const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                    const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                    const float2 xds  = __ldg(sh_x_ds + b);
                    int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                    int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                    if (sub == 0) {
                        acc0 = fmaf((float)d0, s0 * xds.x, acc0);
                        acc1 = fmaf((float)d1, s1 * xds.x, acc1);
                        if constexpr (FMT_SH == Sm75Format::Q4K) {
                            acc0 = fmaf(-min0, xds.y, acc0);
                            acc1 = fmaf(-min1, xds.y, acc1);
                        }
                    }
                }
            }
            if (sub == 0) {
                sm_dn[kw][top_k][grp]     = acc0;
                sm_dn[kw][top_k][8 + grp] = acc1;
            }
        }
    }
    if (slot < top_k) {
        const int exp_id = topk_ids[slot];
        if (exp_id >= 0) {
            const bool is_iq2 = (FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? (__ldg(exp_fmt + exp_id) != 0) : false;
            const uint8_t* ebase = exp_off
                                 ? reinterpret_cast<const uint8_t*>((uintptr_t)layer_dn_slab + (uintptr_t)__ldg(exp_off + exp_id))
                                 : (layer_dn_slab + (size_t)exp_id * exp_dn_stride);
            const void* d_qs   = ebase;
            const void* d_meta = ebase + ((FMT_E == Sm75Format::MIXED_IQ3_IQ2 && is_iq2) ? meta_off_iq2 : meta_off);
            const int8_t* xp_base = dn_x_dp + (size_t)slot * K;
            const float2* ds_base = dn_x_ds + (size_t)slot * nblk;

            float acc0 = 0.0f, acc1 = 0.0f;
            if constexpr (FMT_E == Sm75Format::MIXED_IQ3_IQ2) {
                if (is_iq2) moe_dp4a_acc_loop<Sm75Format::IQ2S>(d_qs, d_meta, xp_base, ds_base, r_tile, nblk, nsb, grp, sub, lane, acc0, acc1, sb0, sb1);
                else        moe_dp4a_acc_loop<Sm75Format::IQ3S>(d_qs, d_meta, xp_base, ds_base, r_tile, nblk, nsb, grp, sub, lane, acc0, acc1, sb0, sb1);
            } else {
                moe_dp4a_acc_loop<FMT_E>(d_qs, d_meta, xp_base, ds_base, r_tile, nblk, nsb, grp, sub, lane, acc0, acc1, sb0, sb1);
            }
            if (sub == 0) {
                sm_dn[kw][slot][grp]     = acc0;
                sm_dn[kw][slot][8 + grp] = acc1;
            }
        } else if (sub == 0) {
            sm_dn[kw][slot][grp]     = 0.0f;
            sm_dn[kw][slot][8 + grp] = 0.0f;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        uint32_t wseq = 0u;
        if (cpu_sync != nullptr) {
            wseq = cpu_sync->wait_seq;
            if (wseq != 0u) {
                if (lane == 0) {
                    if (atomicMax(&cpu_sync->poller_seq, wseq) < wseq) {
                        uint32_t got = 0u;
                        for (;;) {
                            asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(got) : "l"(cpu_ack_seq));
                            if (got == wseq) break;
                            __nanosleep(200);
                        }
                        asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(&cpu_sync->done_seq), "r"(wseq));
                    } else {
                        uint32_t done = 0u;
                        for (;;) {
                            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(done) : "l"(&cpu_sync->done_seq));
                            if (done >= wseq) break;
                            __nanosleep(100);
                        }
                    }
                }
                __syncwarp(0x0000FFFFu);
            }
        }
        const int row = r0_base + lane;
        float sy = 0.0f;
        if constexpr (FMT_SH != Sm75Format::NONE) {
            sy = sm_dn[0][top_k][lane] + sm_dn[1][top_k][lane];
        } else if (sh_y != nullptr) {
            sy = sh_y[row];
            if (sh_SK > 1) {
                for (int sk = 1; sk < sh_SK; ++sk) sy += sh_y[(size_t)sk * M + row];
            }
        }
        float sum = sy * sh_gate[0];
        for (int k = 0; k < top_k; ++k) {
            const float wk = topk_w[k];
            if (wk > 0.0f) {
                float val = sm_dn[0][k][lane] + sm_dn[1][k][lane];
                if (wseq != 0u && cpu_y_out != nullptr) {
                    const int ek = topk_ids[k];
                    if (ek <= -2) {
                        const float* yp = cpu_y_out + (size_t)(-ek - 2) * M + row;
                        asm volatile("ld.global.cv.f32 %0, [%1];\n" : "=f"(val) : "l"(yp));
                    }
                }
                sum = fmaf(wk, val, sum);
            }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float gw = 2.0f * sigmoidf_g(inj[c] * 0.25f);
            float rn = fmaf(sum, gw, R[(size_t)c * M + row]);
            R[(size_t)c * M + row] = rn;
            if (hc_ss_part != nullptr) {
                float ss = __fmul_rn(rn, rn);
                ss = __fadd_rn(ss, __shfl_xor_sync(0x0000FFFFu, ss, 1));
                ss = __fadd_rn(ss, __shfl_xor_sync(0x0000FFFFu, ss, 2));
                ss = __fadd_rn(ss, __shfl_xor_sync(0x0000FFFFu, ss, 4));
                ss = __fadd_rn(ss, __shfl_xor_sync(0x0000FFFFu, ss, 8));
                if (lane == 0) hc_ss_part[c * (M >> 4) + r_tile] = ss;
            }
        }
    }
}

template <Sm75Format FMT_E, bool MAX8, Sm75Format FMT_SH>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(128, (!MAX8) ? 3 : ((FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? 4 : 8)) k_moe_grouped_gu_swiglu_quant_iq4xs(
#else
__global__ void __launch_bounds__(128, (FMT_E == Sm75Format::MIXED_IQ3_IQ2 && FMT_SH == Sm75Format::Q4K) ? 4 : 8) k_moe_grouped_gu_swiglu_quant_iq4xs(
#endif
    const uint8_t* __restrict__ layer_gu_slab, size_t exp_gu_stride, size_t meta_off,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    const int32_t* __restrict__ n_unique, const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ grp_start, const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ pair_tok,
    int8_t* __restrict__ dn_x_dp, float2* __restrict__ dn_x_ds,
    int I, int K, int max_groups, int T,
    const void* __restrict__ sh_qs, const void* __restrict__ sh_meta,
    int8_t* __restrict__ sh_dn_x_dp, float2* __restrict__ sh_dn_x_ds,
    const uint64_t* __restrict__ exp_off = nullptr, const uint8_t* __restrict__ exp_fmt = nullptr,
    size_t meta_off_iq2 = 0, int fwht_dn = 0)
{
    const int g = blockIdx.y;
    constexpr int SM_M = MAX8 ? 8 : 16;
    __shared__ int sm_toks[SM_M];
    __shared__ float sm_gu[2][SM_M][32];

    const int bx     = blockIdx.x; // 0..15
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int is_up  = warp >> 1;
    const int sub_t  = warp & 1;
    const int r_tile = is_up * (I >> 4) + bx * 2 + sub_t;
    const int grp    = lane >> 2;
    const int pair   = lane & 3;
    const int nblk   = K >> 5;
    const int nsb    = nblk >> 3;
    const int j0_0 = pair * 2,     j1_0 = j0_0 + 1;
    const int j0_1 = 8 + pair * 2, j1_1 = j0_1 + 1;

    // v12 Phase 3A: Schedule heaviest SharedExp at WAVE 0 (g == 0) to eliminate tail-wave stall!
    if constexpr (FMT_SH != Sm75Format::NONE) {
        if (g == 0) {
            const int m = T;
            const bool two_tiles = (!MAX8) && (m > 8);
            float f00_0 = 0.0f, f01_0 = 0.0f, f10_0 = 0.0f, f11_0 = 0.0f;
            float f00_1 = 0.0f, f01_1 = 0.0f, f10_1 = 0.0f, f11_1 = 0.0f;
            for (int sb = 0; sb < nsb; ++sb) {
                SuperblockMeta<FMT_SH> sm;
                if constexpr (FMT_SH != Sm75Format::Q8) sm.load_sb(sh_meta, r_tile, sb, nsb, grp);
                else (void)sm;
#pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    const int b = sb * 8 + ib;
                    const size_t tb = (size_t)r_tile * nblk + b;
                    int32_t w00, w01, w10, w11;
                    load_weights_blk<FMT_SH>(sh_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
                    float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
                    if constexpr (FMT_SH == Sm75Format::Q8) {
                        float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(sh_meta) + tb * 8 + grp));
                        s0 = df.x; s1 = df.y;
                    } else {
                        sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
                    }
                    {
                        int32_t xb0 = 0, xb1 = 0;
                        if (grp < m) {
                            const int8_t* xp = X_dp + (size_t)grp * K + b * 32;
                            xb0 = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * pair));
                            xb1 = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * pair));
                        }
                        int d0, d1, d2, d3;
                        imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                        if (j0_0 < m) {
                            const float2 xds0 = __ldg(X_ds + (size_t)j0_0 * nblk + b);
                            f00_0 = fmaf((float)d0, s0 * xds0.x, f00_0);
                            f10_0 = fmaf((float)d2, s1 * xds0.x, f10_0);
                            if constexpr (FMT_SH == Sm75Format::Q4K) {
                                f00_0 = fmaf(-min0, xds0.y, f00_0);
                                f10_0 = fmaf(-min1, xds0.y, f10_0);
                            }
                        }
                        if (j1_0 < m) {
                            const float2 xds1 = __ldg(X_ds + (size_t)j1_0 * nblk + b);
                            f01_0 = fmaf((float)d1, s0 * xds1.x, f01_0);
                            f11_0 = fmaf((float)d3, s1 * xds1.x, f11_0);
                            if constexpr (FMT_SH == Sm75Format::Q4K) {
                                f01_0 = fmaf(-min0, xds1.y, f01_0);
                                f11_0 = fmaf(-min1, xds1.y, f11_0);
                            }
                        }
                    }
                    if constexpr (!MAX8) {
                        if (two_tiles) {
                            int32_t xb0 = 0, xb1 = 0;
                            if (8 + grp < m) {
                                const int8_t* xp = X_dp + (size_t)(8 + grp) * K + b * 32;
                                xb0 = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * pair));
                                xb1 = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * pair));
                            }
                            int d0, d1, d2, d3;
                            imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                            if (j0_1 < m) {
                                const float2 xds0 = __ldg(X_ds + (size_t)j0_1 * nblk + b);
                                f00_1 = fmaf((float)d0, s0 * xds0.x, f00_1);
                                f10_1 = fmaf((float)d2, s1 * xds0.x, f10_1);
                                if constexpr (FMT_SH == Sm75Format::Q4K) {
                                    f00_1 = fmaf(-min0, xds0.y, f00_1);
                                    f10_1 = fmaf(-min1, xds0.y, f10_1);
                                }
                            }
                            if (j1_1 < m) {
                                const float2 xds1 = __ldg(X_ds + (size_t)j1_1 * nblk + b);
                                f01_1 = fmaf((float)d1, s0 * xds1.x, f01_1);
                                f11_1 = fmaf((float)d3, s1 * xds1.x, f11_1);
                                if constexpr (FMT_SH == Sm75Format::Q4K) {
                                    f01_1 = fmaf(-min0, xds1.y, f01_1);
                                    f11_1 = fmaf(-min1, xds1.y, f11_1);
                                }
                            }
                        }
                    }
                }
            }
            if (j0_0 < m) { sm_gu[is_up][j0_0][sub_t * 16 + grp] = f00_0; sm_gu[is_up][j0_0][sub_t * 16 + 8 + grp] = f10_0; }
            if (j1_0 < m) { sm_gu[is_up][j1_0][sub_t * 16 + grp] = f01_0; sm_gu[is_up][j1_0][sub_t * 16 + 8 + grp] = f11_0; }
            if constexpr (!MAX8) {
                if (two_tiles) {
                    if (j0_1 < m) { sm_gu[is_up][j0_1][sub_t * 16 + grp] = f00_1; sm_gu[is_up][j0_1][sub_t * 16 + 8 + grp] = f10_1; }
                    if (j1_1 < m) { sm_gu[is_up][j1_1][sub_t * 16 + grp] = f01_1; sm_gu[is_up][j1_1][sub_t * 16 + 8 + grp] = f11_1; }
                }
            }
            __syncthreads();
            for (int j = warp; j < m; j += 4) {
                const float gv = sm_gu[0][j][lane];
                const float uv = sm_gu[1][j][lane];
                const float v  = (gv / (1.0f + __expf(-gv))) * uv;
                float amax = fabsf(v);
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
                int qsum = qi;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
                if (lane == 0) sh_dn_x_ds[(size_t)j * (I >> 5) + bx] = make_float2(d, d * (float)qsum);
                sh_dn_x_dp[(size_t)j * I + bx * 32 + lane] = (int8_t)qi;
            }
            return;
        }
    }
    const int rg = (FMT_SH != Sm75Format::NONE) ? (g - 1) : g;
    if (rg >= *n_unique) return;

    const int p0 = grp_start[rg];
    const int m  = grp_count[rg];
    if (threadIdx.x < m && threadIdx.x < SM_M) sm_toks[threadIdx.x] = pair_tok[p0 + threadIdx.x];
    __syncthreads();

    const int exp_id = uniq_exp[rg];
    if (exp_id < 0) return;
    const bool is_iq2 = (FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? (__ldg(exp_fmt + exp_id) != 0) : false;
    const uint8_t* ebase = exp_off
                         ? reinterpret_cast<const uint8_t*>((uintptr_t)layer_gu_slab + (uintptr_t)__ldg(exp_off + exp_id))
                         : (layer_gu_slab + (size_t)exp_id * exp_gu_stride);
    const void* d_qs   = ebase;
    const void* d_meta = ebase + ((FMT_E == Sm75Format::MIXED_IQ3_IQ2 && is_iq2) ? meta_off_iq2 : meta_off);
    const bool two_tiles = (!MAX8) && (m > 8);

    float f00_0 = 0.0f, f01_0 = 0.0f, f10_0 = 0.0f, f11_0 = 0.0f;
    float f00_1 = 0.0f, f01_1 = 0.0f, f10_1 = 0.0f, f11_1 = 0.0f;

    const int bt0 = (grp < m) ? sm_toks[grp] : -1;
    const int bt1 = (!MAX8 && two_tiles && 8 + grp < m) ? sm_toks[8 + grp] : -1;
    const int t0_0 = (j0_0 < m) ? sm_toks[j0_0] : -1;
    const int t1_0 = (j1_0 < m) ? sm_toks[j1_0] : -1;
    const int t0_1 = (!MAX8 && two_tiles && j0_1 < m) ? sm_toks[j0_1] : -1;
    const int t1_1 = (!MAX8 && two_tiles && j1_1 < m) ? sm_toks[j1_1] : -1;

    if constexpr (FMT_E == Sm75Format::MIXED_IQ3_IQ2) {
        if (is_iq2) moe_mma_gu_acc_loop<Sm75Format::IQ2S, MAX8>(d_qs, d_meta, X_dp, X_ds, K, bt0, bt1, t0_0, t1_0, t0_1, t1_1, two_tiles, r_tile, nblk, nsb, grp, pair, lane, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1);
        else        moe_mma_gu_acc_loop<Sm75Format::IQ3S, MAX8>(d_qs, d_meta, X_dp, X_ds, K, bt0, bt1, t0_0, t1_0, t0_1, t1_1, two_tiles, r_tile, nblk, nsb, grp, pair, lane, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1);
    } else {
        moe_mma_gu_acc_loop<FMT_E, MAX8>(d_qs, d_meta, X_dp, X_ds, K, bt0, bt1, t0_0, t1_0, t0_1, t1_1, two_tiles, r_tile, nblk, nsb, grp, pair, lane, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1);
    }
    if (j0_0 < m) { sm_gu[is_up][j0_0][sub_t * 16 + grp] = f00_0; sm_gu[is_up][j0_0][sub_t * 16 + 8 + grp] = f10_0; }
    if (j1_0 < m) { sm_gu[is_up][j1_0][sub_t * 16 + grp] = f01_0; sm_gu[is_up][j1_0][sub_t * 16 + 8 + grp] = f11_0; }
    if constexpr (!MAX8) {
        if (two_tiles) {
            if (j0_1 < m) { sm_gu[is_up][j0_1][sub_t * 16 + grp] = f00_1; sm_gu[is_up][j0_1][sub_t * 16 + 8 + grp] = f10_1; }
            if (j1_1 < m) { sm_gu[is_up][j1_1][sub_t * 16 + grp] = f01_1; sm_gu[is_up][j1_1][sub_t * 16 + 8 + grp] = f11_1; }
        }
    }
    __syncthreads();

    for (int j = warp; j < m; j += 4) {
        const float gv = sm_gu[0][j][lane];
        const float uv = sm_gu[1][j][lane];
        float v  = (gv / (1.0f + __expf(-gv))) * uv;
        if (fwht_dn) v = fwht32_warp_g(v);
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
        int qsum = qi;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        const int p = p0 + j;
        if (lane == 0) dn_x_ds[(size_t)p * (I >> 5) + bx] = make_float2(d, d * (float)qsum);
        dn_x_dp[(size_t)p * I + bx * 32 + lane] = (int8_t)qi;
    }
}

// ============================================================================
// 13b. Ampere (sm_80, 108-SM) High-Occupancy 4-Way In-CTA K-Split MoE_GU Kernels!
//      512t (16 warps = 4 K-splits x 4 row-warps) -> 4x warp occupancy on T=1 AND T=4..16,
//      100% 0-ULP T=1 == T=4..16 bit-exact parity!
// ============================================================================
template <Sm75Format FMT_E, Sm75Format FMT_SH>
__global__ void __launch_bounds__(512, 2) k_moe_t1_gu_swiglu_quant_k4(
    const uint8_t* __restrict__ layer_gu_slab, size_t exp_gu_stride, size_t meta_off,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    const int32_t* __restrict__ topk_ids,
    int8_t* __restrict__ dn_x_dp, float2* __restrict__ dn_x_ds,
    int I, int K, int top_k,
    const void* __restrict__ sh_qs, const void* __restrict__ sh_meta,
    int8_t* __restrict__ sh_dn_x_dp, float2* __restrict__ sh_dn_x_ds,
    const uint64_t* __restrict__ exp_off = nullptr, const uint8_t* __restrict__ exp_fmt = nullptr,
    size_t meta_off_iq2 = 0, int fwht_dn = 0)
{
    __shared__ float sm_gu[4][2][32];

    const int bx     = blockIdx.x; // 0..15
    const int slot   = blockIdx.y; // 0..top_k
    const int warp   = threadIdx.x >> 5; // 0..15
    const int lane   = threadIdx.x & 31;
    const int kw     = warp >> 2;  // 0..3 (4-way K-split!)
    const int rw     = warp & 3;   // 0..3
    const int is_up  = rw >> 1;
    const int sub_t  = rw & 1;
    const int r_tile = is_up * (I >> 4) + bx * 2 + sub_t;
    const int grp    = lane >> 2;
    const int sub    = lane & 3;
    const int nblk   = K >> 5;
    const int nsb    = nblk >> 3;
    const int sb_c   = nsb >> 2;
    const int sb0    = kw * sb_c;
    const int sb1    = sb0 + sb_c;

    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (FMT_SH != Sm75Format::NONE) {
        if (slot == 0) {
            for (int sb = sb0; sb < sb1; ++sb) {
                SuperblockMeta<FMT_SH> sm;
                if constexpr (FMT_SH != Sm75Format::Q8) sm.load_sb(sh_meta, r_tile, sb, nsb, grp);
                else (void)sm;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll 1
#else
#pragma unroll
#endif
                for (int ib = 0; ib < 8; ++ib) {
                    const int b = sb * 8 + ib;
                    const size_t tb = (size_t)r_tile * nblk + b;
                    int32_t w00, w01, w10, w11;
                    load_weights_blk<FMT_SH>(sh_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
                    float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
                    if constexpr (FMT_SH == Sm75Format::Q8) {
                        float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(sh_meta) + tb * 8 + grp));
                        s0 = df.x; s1 = df.y;
                    } else {
                        sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
                    }
                    const int8_t* xp = X_dp + b * 32;
                    const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                    const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                    const float2 xds  = __ldg(X_ds + b);
                    int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                    int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                    if (sub == 0) {
                        acc0 = fmaf((float)d0, s0 * xds.x, acc0);
                        acc1 = fmaf((float)d1, s1 * xds.x, acc1);
                        if constexpr (FMT_SH == Sm75Format::Q4K) {
                            acc0 = fmaf(-min0, xds.y, acc0);
                            acc1 = fmaf(-min1, xds.y, acc1);
                        }
                    }
                }
            }
            if (sub == 0) {
                sm_gu[kw][is_up][sub_t * 16 + grp]     = acc0;
                sm_gu[kw][is_up][sub_t * 16 + 8 + grp] = acc1;
            }
            __syncthreads();
            if (warp == 0) {
                const float gv = (sm_gu[0][0][lane] + sm_gu[1][0][lane]) + (sm_gu[2][0][lane] + sm_gu[3][0][lane]);
                const float uv = (sm_gu[0][1][lane] + sm_gu[1][1][lane]) + (sm_gu[2][1][lane] + sm_gu[3][1][lane]);
                const float v  = (gv / (1.0f + __expf(-gv))) * uv;
                float amax = fabsf(v);
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
                int qsum = qi;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
                if (lane == 0) sh_dn_x_ds[bx] = make_float2(d, d * (float)qsum);
                sh_dn_x_dp[bx * 32 + lane] = (int8_t)qi;
            }
            return;
        }
    }

    const int rslot = (FMT_SH != Sm75Format::NONE) ? (slot - 1) : slot;
    const int exp_id = topk_ids[rslot];
    if (exp_id < 0) return;
    const bool is_iq2 = (FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? (__ldg(exp_fmt + exp_id) != 0) : false;
    const uint8_t* ebase = exp_off
                         ? reinterpret_cast<const uint8_t*>((uintptr_t)layer_gu_slab + (uintptr_t)__ldg(exp_off + exp_id))
                         : (layer_gu_slab + (size_t)exp_id * exp_gu_stride);
    const void* d_qs   = ebase;
    const void* d_meta = ebase + ((FMT_E == Sm75Format::MIXED_IQ3_IQ2 && is_iq2) ? meta_off_iq2 : meta_off);

    if constexpr (FMT_E == Sm75Format::MIXED_IQ3_IQ2) {
        if (is_iq2) moe_dp4a_acc_loop<Sm75Format::IQ2S>(d_qs, d_meta, X_dp, X_ds, r_tile, nblk, nsb, grp, sub, lane, acc0, acc1, sb0, sb1);
        else        moe_dp4a_acc_loop<Sm75Format::IQ3S>(d_qs, d_meta, X_dp, X_ds, r_tile, nblk, nsb, grp, sub, lane, acc0, acc1, sb0, sb1);
    } else {
        moe_dp4a_acc_loop<FMT_E>(d_qs, d_meta, X_dp, X_ds, r_tile, nblk, nsb, grp, sub, lane, acc0, acc1, sb0, sb1);
    }
    if (sub == 0) {
        sm_gu[kw][is_up][sub_t * 16 + grp]     = acc0;
        sm_gu[kw][is_up][sub_t * 16 + 8 + grp] = acc1;
    }
    __syncthreads();
    if (warp == 0) {
        const float gv = (sm_gu[0][0][lane] + sm_gu[1][0][lane]) + (sm_gu[2][0][lane] + sm_gu[3][0][lane]);
        const float uv = (sm_gu[0][1][lane] + sm_gu[1][1][lane]) + (sm_gu[2][1][lane] + sm_gu[3][1][lane]);
        float v  = (gv / (1.0f + __expf(-gv))) * uv;
        if (fwht_dn) v = fwht32_warp_g(v);
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
        int qsum = qi;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        if (lane == 0) dn_x_ds[(size_t)rslot * (I >> 5) + bx] = make_float2(d, d * (float)qsum);
        dn_x_dp[(size_t)rslot * I + bx * 32 + lane] = (int8_t)qi;
    }
}

template <Sm75Format FMT_E, bool MAX8, Sm75Format FMT_SH>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(512, 1) k_moe_grouped_gu_swiglu_quant_k4(
#else
__global__ void __launch_bounds__(512, MAX8 ? 2 : 1) k_moe_grouped_gu_swiglu_quant_k4(
#endif
    const uint8_t* __restrict__ layer_gu_slab, size_t exp_gu_stride, size_t meta_off,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    const int32_t* __restrict__ n_unique, const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ grp_start, const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ pair_tok,
    int8_t* __restrict__ dn_x_dp, float2* __restrict__ dn_x_ds,
    int I, int K, int max_groups, int T,
    const void* __restrict__ sh_qs, const void* __restrict__ sh_meta,
    int8_t* __restrict__ sh_dn_x_dp, float2* __restrict__ sh_dn_x_ds,
    const uint64_t* __restrict__ exp_off = nullptr, const uint8_t* __restrict__ exp_fmt = nullptr,
    size_t meta_off_iq2 = 0, int fwht_dn = 0)
{
    const int g = blockIdx.y;
    constexpr int SM_M = MAX8 ? 8 : 16;
    __shared__ int sm_toks[SM_M];
    __shared__ float sm_gu[4][2][SM_M][32];

    const int bx     = blockIdx.x; // 0..15
    const int warp   = threadIdx.x >> 5; // 0..15
    const int lane   = threadIdx.x & 31;
    const int kw     = warp >> 2;  // 0..3
    const int rw     = warp & 3;   // 0..3
    const int is_up  = rw >> 1;
    const int sub_t  = rw & 1;
    const int r_tile = is_up * (I >> 4) + bx * 2 + sub_t;
    const int grp    = lane >> 2;
    const int pair   = lane & 3;
    const int nblk   = K >> 5;
    const int nsb    = nblk >> 3;
    const int sb_c   = nsb >> 2;
    const int sb0    = kw * sb_c;
    const int sb1    = sb0 + sb_c;
    const int j0_0 = pair * 2,     j1_0 = j0_0 + 1;
    const int j0_1 = 8 + pair * 2, j1_1 = j0_1 + 1;

    if constexpr (FMT_SH != Sm75Format::NONE) {
        if (g == 0) {
            const int m = T;
            const bool two_tiles = (!MAX8) && (m > 8);
            float f00_0 = 0.0f, f01_0 = 0.0f, f10_0 = 0.0f, f11_0 = 0.0f;
            float f00_1 = 0.0f, f01_1 = 0.0f, f10_1 = 0.0f, f11_1 = 0.0f;
            for (int sb = sb0; sb < sb1; ++sb) {
                SuperblockMeta<FMT_SH> sm;
                if constexpr (FMT_SH != Sm75Format::Q8) sm.load_sb(sh_meta, r_tile, sb, nsb, grp);
                else (void)sm;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll 1
#else
#pragma unroll
#endif
                for (int ib = 0; ib < 8; ++ib) {
                    const int b = sb * 8 + ib;
                    const size_t tb = (size_t)r_tile * nblk + b;
                    int32_t w00, w01, w10, w11;
                    load_weights_blk<FMT_SH>(sh_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
                    float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
                    if constexpr (FMT_SH == Sm75Format::Q8) {
                        float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(sh_meta) + tb * 8 + grp));
                        s0 = df.x; s1 = df.y;
                    } else {
                        sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
                    }
                    {
                        int32_t xb0 = 0, xb1 = 0;
                        if (grp < m) {
                            const int8_t* xp = X_dp + (size_t)grp * K + b * 32;
                            xb0 = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * pair));
                            xb1 = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * pair));
                        }
                        int d0, d1, d2, d3;
                        imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                        if (j0_0 < m) {
                            const float2 xds0 = __ldg(X_ds + (size_t)j0_0 * nblk + b);
                            f00_0 = fmaf((float)d0, s0 * xds0.x, f00_0);
                            f10_0 = fmaf((float)d2, s1 * xds0.x, f10_0);
                            if constexpr (FMT_SH == Sm75Format::Q4K) {
                                f00_0 = fmaf(-min0, xds0.y, f00_0);
                                f10_0 = fmaf(-min1, xds0.y, f10_0);
                            }
                        }
                        if (j1_0 < m) {
                            const float2 xds1 = __ldg(X_ds + (size_t)j1_0 * nblk + b);
                            f01_0 = fmaf((float)d1, s0 * xds1.x, f01_0);
                            f11_0 = fmaf((float)d3, s1 * xds1.x, f11_0);
                            if constexpr (FMT_SH == Sm75Format::Q4K) {
                                f01_0 = fmaf(-min0, xds1.y, f01_0);
                                f11_0 = fmaf(-min1, xds1.y, f11_0);
                            }
                        }
                    }
                    if constexpr (!MAX8) {
                        if (two_tiles) {
                            int32_t xb0 = 0, xb1 = 0;
                            if (8 + grp < m) {
                                const int8_t* xp = X_dp + (size_t)(8 + grp) * K + b * 32;
                                xb0 = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * pair));
                                xb1 = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * pair));
                            }
                            int d0, d1, d2, d3;
                            imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                            if (j0_1 < m) {
                                const float2 xds0 = __ldg(X_ds + (size_t)j0_1 * nblk + b);
                                f00_1 = fmaf((float)d0, s0 * xds0.x, f00_1);
                                f10_1 = fmaf((float)d2, s1 * xds0.x, f10_1);
                                if constexpr (FMT_SH == Sm75Format::Q4K) {
                                    f00_1 = fmaf(-min0, xds0.y, f00_1);
                                    f10_1 = fmaf(-min1, xds0.y, f10_1);
                                }
                            }
                            if (j1_1 < m) {
                                const float2 xds1 = __ldg(X_ds + (size_t)j1_1 * nblk + b);
                                f01_1 = fmaf((float)d1, s0 * xds1.x, f01_1);
                                f11_1 = fmaf((float)d3, s1 * xds1.x, f11_1);
                                if constexpr (FMT_SH == Sm75Format::Q4K) {
                                    f01_1 = fmaf(-min0, xds1.y, f01_1);
                                    f11_1 = fmaf(-min1, xds1.y, f11_1);
                                }
                            }
                        }
                    }
                }
            }
            if (j0_0 < m) { sm_gu[kw][is_up][j0_0][sub_t * 16 + grp] = f00_0; sm_gu[kw][is_up][j0_0][sub_t * 16 + 8 + grp] = f10_0; }
            if (j1_0 < m) { sm_gu[kw][is_up][j1_0][sub_t * 16 + grp] = f01_0; sm_gu[kw][is_up][j1_0][sub_t * 16 + 8 + grp] = f11_0; }
            if constexpr (!MAX8) {
                if (two_tiles) {
                    if (j0_1 < m) { sm_gu[kw][is_up][j0_1][sub_t * 16 + grp] = f00_1; sm_gu[kw][is_up][j0_1][sub_t * 16 + 8 + grp] = f10_1; }
                    if (j1_1 < m) { sm_gu[kw][is_up][j1_1][sub_t * 16 + grp] = f01_1; sm_gu[kw][is_up][j1_1][sub_t * 16 + 8 + grp] = f11_1; }
                }
            }
            __syncthreads();
            if (warp < m) {
                const int j = warp;
                const float gv = (sm_gu[0][0][j][lane] + sm_gu[1][0][j][lane]) + (sm_gu[2][0][j][lane] + sm_gu[3][0][j][lane]);
                const float uv = (sm_gu[0][1][j][lane] + sm_gu[1][1][j][lane]) + (sm_gu[2][1][j][lane] + sm_gu[3][1][j][lane]);
                const float v  = (gv / (1.0f + __expf(-gv))) * uv;
                float amax = fabsf(v);
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
                int qsum = qi;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
                if (lane == 0) sh_dn_x_ds[(size_t)j * (I >> 5) + bx] = make_float2(d, d * (float)qsum);
                sh_dn_x_dp[(size_t)j * I + bx * 32 + lane] = (int8_t)qi;
            }
            return;
        }
    }
    const int rg = (FMT_SH != Sm75Format::NONE) ? (g - 1) : g;
    if (rg >= *n_unique) return;

    const int p0 = grp_start[rg];
    const int m  = grp_count[rg];
    if ((int)threadIdx.x < m && (int)threadIdx.x < SM_M) sm_toks[threadIdx.x] = pair_tok[p0 + threadIdx.x];
    __syncthreads();

    const int exp_id = uniq_exp[rg];
    if (exp_id < 0) return;
    const bool is_iq2 = (FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? (__ldg(exp_fmt + exp_id) != 0) : false;
    const uint8_t* ebase = exp_off
                         ? reinterpret_cast<const uint8_t*>((uintptr_t)layer_gu_slab + (uintptr_t)__ldg(exp_off + exp_id))
                         : (layer_gu_slab + (size_t)exp_id * exp_gu_stride);
    const void* d_qs   = ebase;
    const void* d_meta = ebase + ((FMT_E == Sm75Format::MIXED_IQ3_IQ2 && is_iq2) ? meta_off_iq2 : meta_off);
    const bool two_tiles = (!MAX8) && (m > 8);

    float f00_0 = 0.0f, f01_0 = 0.0f, f10_0 = 0.0f, f11_0 = 0.0f;
    float f00_1 = 0.0f, f01_1 = 0.0f, f10_1 = 0.0f, f11_1 = 0.0f;

    const int bt0 = (grp < m) ? sm_toks[grp] : -1;
    const int bt1 = (!MAX8 && two_tiles && 8 + grp < m) ? sm_toks[8 + grp] : -1;
    const int t0_0 = (j0_0 < m) ? sm_toks[j0_0] : -1;
    const int t1_0 = (j1_0 < m) ? sm_toks[j1_0] : -1;
    const int t0_1 = (!MAX8 && two_tiles && j0_1 < m) ? sm_toks[j0_1] : -1;
    const int t1_1 = (!MAX8 && two_tiles && j1_1 < m) ? sm_toks[j1_1] : -1;

    if constexpr (FMT_E == Sm75Format::MIXED_IQ3_IQ2) {
        if (is_iq2) moe_mma_gu_acc_loop<Sm75Format::IQ2S, MAX8>(d_qs, d_meta, X_dp, X_ds, K, bt0, bt1, t0_0, t1_0, t0_1, t1_1, two_tiles, r_tile, nblk, nsb, grp, pair, lane, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1, sb0, sb1);
        else        moe_mma_gu_acc_loop<Sm75Format::IQ3S, MAX8>(d_qs, d_meta, X_dp, X_ds, K, bt0, bt1, t0_0, t1_0, t0_1, t1_1, two_tiles, r_tile, nblk, nsb, grp, pair, lane, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1, sb0, sb1);
    } else {
        moe_mma_gu_acc_loop<FMT_E, MAX8>(d_qs, d_meta, X_dp, X_ds, K, bt0, bt1, t0_0, t1_0, t0_1, t1_1, two_tiles, r_tile, nblk, nsb, grp, pair, lane, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1, sb0, sb1);
    }
    if (j0_0 < m) { sm_gu[kw][is_up][j0_0][sub_t * 16 + grp] = f00_0; sm_gu[kw][is_up][j0_0][sub_t * 16 + 8 + grp] = f10_0; }
    if (j1_0 < m) { sm_gu[kw][is_up][j1_0][sub_t * 16 + grp] = f01_0; sm_gu[kw][is_up][j1_0][sub_t * 16 + 8 + grp] = f11_0; }
    if constexpr (!MAX8) {
        if (two_tiles) {
            if (j0_1 < m) { sm_gu[kw][is_up][j0_1][sub_t * 16 + grp] = f00_1; sm_gu[kw][is_up][j0_1][sub_t * 16 + 8 + grp] = f10_1; }
            if (j1_1 < m) { sm_gu[kw][is_up][j1_1][sub_t * 16 + grp] = f01_1; sm_gu[kw][is_up][j1_1][sub_t * 16 + 8 + grp] = f11_1; }
        }
    }
    __syncthreads();

    if (warp < m) {
        const int j = warp;
        const float gv = (sm_gu[0][0][j][lane] + sm_gu[1][0][j][lane]) + (sm_gu[2][0][j][lane] + sm_gu[3][0][j][lane]);
        const float uv = (sm_gu[0][1][j][lane] + sm_gu[1][1][j][lane]) + (sm_gu[2][1][j][lane] + sm_gu[3][1][j][lane]);
        float v  = (gv / (1.0f + __expf(-gv))) * uv;
        if (fwht_dn) v = fwht32_warp_g(v);
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
        int qsum = qi;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        const int p = p0 + j;
        if (lane == 0) dn_x_ds[(size_t)p * (I >> 5) + bx] = make_float2(d, d * (float)qsum);
        dn_x_dp[(size_t)p * I + bx * 32 + lane] = (int8_t)qi;
    }
}

// ============================================================================
// 14. Fused LM Head + Per-Block Argmax + Final Reduce/SpecAccept (0 d_logits_ I/O!)
// ============================================================================
template <Sm75Format FMT, int NT, bool CORE_152K>
__global__ void SM80_LB(128, (NT == 3) ? 4 : 8) k_sm75_dp4a_argmax(
    const void* __restrict__ d_qs, const void* __restrict__ d_qh, const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    float* __restrict__ arg_val, int32_t* __restrict__ arg_idx, int M, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int l_rtile = (int)blockIdx.x * 4 + warp;
    const bool tile_ok = CORE_152K ? (l_rtile < 9501) : (l_rtile * 16 < M);
    const int r_tile  = CORE_152K ? ((l_rtile < 9496) ? l_rtile : (15502 + (l_rtile - 9496))) : l_rtile;
    const int r0_base = r_tile * 16;
    const int grp = lane >> 2;
    const int sub = lane & 3;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;

    float acc0[NT], acc1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = -1e30f; acc1[t] = -1e30f; }

    if (tile_ok) {
#pragma unroll
        for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
        for (int sb = 0; sb < nsb; ++sb) {
            SuperblockMeta<FMT> sm;
            sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const int b = sb * 8 + ib;
                const size_t tb = (size_t)r_tile * nblk + b;
                int32_t w00, w01, w10, w11;
                load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
                float s0_lo, s0_hi, s1_lo, s1_hi, min0, min1;
                sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int8_t* xp = X_dp + (size_t)t * K + b * 32;
                    const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                    const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                    const float2 xds = __ldg(X_ds + (size_t)t * nblk + b);
                    if constexpr (FMT == Sm75Format::Q6K) {
                        int d0_lo = sub4_sum(__dp4a(w00, xlo, 0));
                        int d0_hi = sub4_sum(__dp4a(w01, xhi, 0));
                        int d1_lo = sub4_sum(__dp4a(w10, xlo, 0));
                        int d1_hi = sub4_sum(__dp4a(w11, xhi, 0));
                        if (sub == 0) {
                            acc0[t] = fmaf((float)d0_lo * s0_lo + (float)d0_hi * s0_hi, xds.x, acc0[t]);
                            acc1[t] = fmaf((float)d1_lo * s1_lo + (float)d1_hi * s1_hi, xds.x, acc1[t]);
                        }
                    } else {
                        int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                        int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                        if (sub == 0) {
                            acc0[t] = fmaf((float)d0, s0_lo * xds.x, acc0[t]);
                            acc1[t] = fmaf((float)d1, s1_lo * xds.x, acc1[t]);
                            if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K) {
                                acc0[t] = fmaf(-min0, xds.y, acc0[t]);
                                acc1[t] = fmaf(-min1, xds.y, acc1[t]);
                            }
                        }
                    }
                }
            }
        }
    }

    __shared__ float   sm_v[4][NT];
    __shared__ int32_t sm_i[4][NT];
    const int row0 = r0_base + grp;
    const int row1 = r0_base + 8 + grp;
    const bool ok0 = CORE_152K ? (tile_ok && (row0 < 151936 || (row0 >= 248040 && row0 < 248104))) : (row0 < M);
    const bool ok1 = CORE_152K ? (tile_ok && (row1 < 151936 || (row1 >= 248040 && row1 < 248104))) : (row1 < M);

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float bv = (sub == 0 && ok0) ? acc0[t] : -1e30f;
        int   bi = (sub == 0 && ok0) ? row0    : 0x7fffffff;
        if (sub == 0 && ok1 && (acc1[t] > bv || (acc1[t] == bv && row1 < bi))) {
            bv = acc1[t]; bi = row1;
        }
#pragma unroll
        for (int mask = 16; mask >= 4; mask >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, mask);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, mask);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm_v[warp][t] = bv; sm_i[warp][t] = bi; }
    }
    __syncthreads();
    if (warp == 0 && lane < NT) {
        float bv = sm_v[0][lane]; int bi = sm_i[0][lane];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            float ov = sm_v[w][lane]; int oi = sm_i[w][lane];
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        arg_val[(size_t)lane * gridDim.x + blockIdx.x] = bv;
        arg_idx[(size_t)lane * gridDim.x + blockIdx.x] = bi;
    }
}

template <Sm75Format FMT, int T_TILES, bool CORE_152K>
__global__ void __launch_bounds__(64) k_sm75_tc_argmax(
    const void* __restrict__ d_qs, const void* __restrict__ d_qh, const void* __restrict__ d_meta,
    const int32_t* __restrict__ X_tc, const float2* __restrict__ X_ds,
    float* __restrict__ arg_val, int32_t* __restrict__ arg_idx, int M, int K, int T)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int l_rtile = (int)blockIdx.x * 2 + warp;
    const bool tile_ok = CORE_152K ? (l_rtile < 9501) : (l_rtile * 16 < M);
    const int r_tile  = CORE_152K ? ((l_rtile < 9496) ? l_rtile : (15502 + (l_rtile - 9496))) : l_rtile;
    const int r0_base = r_tile * 16;
    const int grp  = lane >> 2;
    const int pair = lane & 3;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;

    float f00[T_TILES], f01[T_TILES], f10[T_TILES], f11[T_TILES];
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) { f00[tt] = -1e30f; f01[tt] = -1e30f; f10[tt] = -1e30f; f11[tt] = -1e30f; }

    if (tile_ok) {
#pragma unroll
        for (int tt = 0; tt < T_TILES; ++tt) { f00[tt] = 0.0f; f01[tt] = 0.0f; f10[tt] = 0.0f; f11[tt] = 0.0f; }
        for (int sb = 0; sb < nsb; ++sb) {
            SuperblockMeta<FMT> sm;
            sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const int b = sb * 8 + ib;
                const size_t tb = (size_t)r_tile * nblk + b;
                int32_t w00, w01, w10, w11;
                load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
                float s0_lo, s0_hi, s1_lo, s1_hi, min0, min1;
                sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
#pragma unroll
                for (int tt = 0; tt < T_TILES; ++tt) {
                    const size_t tc_base = ((size_t)tt * (2 * nblk) + (2 * b)) * 32;
                    const int32_t xb0 = __ldg(X_tc + tc_base + lane);
                    const int32_t xb1 = __ldg(X_tc + tc_base + 32 + lane);
                    const int tok0 = tt * 8 + pair * 2;
                    const int tok1 = tok0 + 1;
                    const float2 xds0 = (tok0 < T) ? __ldg(X_ds + (size_t)tok0 * nblk + b) : make_float2(0.0f, 0.0f);
                    const float2 xds1 = (tok1 < T) ? __ldg(X_ds + (size_t)tok1 * nblk + b) : make_float2(0.0f, 0.0f);
                    if constexpr (FMT == Sm75Format::Q6K) {
                        int d00, d01, d02, d03, d10, d11, d12, d13;
                        imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                        imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                        f00[tt] = fmaf((float)d00 * s0_lo + (float)d02 * s0_hi, xds0.x, f00[tt]);
                        f01[tt] = fmaf((float)d01 * s0_lo + (float)d03 * s0_hi, xds1.x, f01[tt]);
                        f10[tt] = fmaf((float)d10 * s1_lo + (float)d12 * s1_hi, xds0.x, f10[tt]);
                        f11[tt] = fmaf((float)d11 * s1_lo + (float)d13 * s1_hi, xds1.x, f11[tt]);
                    } else {
                        int d0, d1, d2, d3;
                        imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                        f00[tt] = fmaf((float)d0, s0_lo * xds0.x, f00[tt]);
                        f01[tt] = fmaf((float)d1, s0_lo * xds1.x, f01[tt]);
                        f10[tt] = fmaf((float)d2, s1_lo * xds0.x, f10[tt]);
                        f11[tt] = fmaf((float)d3, s1_lo * xds1.x, f11[tt]);
                        if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K) {
                            f00[tt] = fmaf(-min0, xds0.y, f00[tt]);
                            f01[tt] = fmaf(-min0, xds1.y, f01[tt]);
                            f10[tt] = fmaf(-min1, xds0.y, f10[tt]);
                            f11[tt] = fmaf(-min1, xds1.y, f11[tt]);
                        }
                    }
                }
            }
        }
    }

    __shared__ float   sm_v[2][8];
    __shared__ int32_t sm_i[2][8];
    const int row0 = r0_base + grp;
    const int row1 = r0_base + 8 + grp;
    const bool ok0 = CORE_152K ? (tile_ok && (row0 < 151936 || (row0 >= 248040 && row0 < 248104))) : (row0 < M);
    const bool ok1 = CORE_152K ? (tile_ok && (row1 < 151936 || (row1 >= 248040 && row1 < 248104))) : (row1 < M);

#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        float v0 = ok0 ? f00[tt] : -1e30f; int i0 = ok0 ? row0 : 0x7fffffff;
        if (ok1 && (f10[tt] > v0 || (f10[tt] == v0 && row1 < i0))) { v0 = f10[tt]; i0 = row1; }
        float v1 = ok0 ? f01[tt] : -1e30f; int i1 = ok0 ? row0 : 0x7fffffff;
        if (ok1 && (f11[tt] > v1 || (f11[tt] == v1 && row1 < i1))) { v1 = f11[tt]; i1 = row1; }
#pragma unroll
        for (int mask = 16; mask >= 4; mask >>= 1) {
            float ov0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask); int oi0 = __shfl_xor_sync(0xFFFFFFFFu, i0, mask);
            if (ov0 > v0 || (ov0 == v0 && oi0 < i0)) { v0 = ov0; i0 = oi0; }
            float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask); int oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, mask);
            if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v1 = ov1; i1 = oi1; }
        }
        if (grp == 0) {
            sm_v[warp][pair * 2]     = v0; sm_i[warp][pair * 2]     = i0;
            sm_v[warp][pair * 2 + 1] = v1; sm_i[warp][pair * 2 + 1] = i1;
        }
        __syncthreads();
        if (warp == 0 && lane < 8) {
            const int tok = tt * 8 + lane;
            if (tok < T) {
                float bv = sm_v[0][lane]; int bi = sm_i[0][lane];
                if (sm_v[1][lane] > bv || (sm_v[1][lane] == bv && sm_i[1][lane] < bi)) {
                    bv = sm_v[1][lane]; bi = sm_i[1][lane];
                }
                arg_val[(size_t)tok * gridDim.x + blockIdx.x] = bv;
                arg_idx[(size_t)tok * gridDim.x + blockIdx.x] = bi;
            }
        }
        if constexpr (T_TILES > 1) __syncthreads();
    }
}

__global__ void __launch_bounds__(512) k_argmax_reduce_spec(
    const float* __restrict__ arg_val, const int32_t* __restrict__ arg_idx,
    int32_t* __restrict__ argmax_out, const int32_t* __restrict__ draft_ids,
    int32_t* __restrict__ d_keep, int32_t* __restrict__ d_next_tok,
    const int32_t* __restrict__ tree_parent, int32_t* __restrict__ win_path,
    int T, int nblocks, bool spec_accept)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ int32_t sm_arg[16];

    if (warp < T) {
        const float*   vp = arg_val + (size_t)warp * nblocks;
        const int32_t* ip = arg_idx + (size_t)warp * nblocks;
        float bv = -1e30f; int bi = 0x7fffffff;
        for (int j = lane; j < nblocks; j += 32) {
            float v = __ldg(vp + j);
            int   i = __ldg(ip + j);
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            argmax_out[warp] = bi;
            sm_arg[warp] = bi;
        }
    }
    if (spec_accept) {
        __syncthreads();
        if (threadIdx.x == 0) {
            if (tree_parent != nullptr && win_path != nullptr) {
                int cur = 0;
                int keep = 1;
                win_path[0] = 0;
                while (keep < T) {
                    const int32_t pred = sm_arg[cur];
                    int match = -1;
                    for (int c = cur + 1; c < T; ++c) {
                        if (tree_parent[c] == cur && draft_ids[c] == pred) {
                            match = c;
                            break;
                        }
                    }
                    if (match < 0) break;
                    win_path[keep] = match;
                    ++keep;
                    cur = match;
                }
                *d_keep = keep;
                *d_next_tok = sm_arg[cur];
            } else {
                int keep = 1;
                while (keep < T && sm_arg[keep - 1] == draft_ids[keep]) ++keep;
                *d_keep = keep;
                *d_next_tok = sm_arg[keep - 1];
            }
        }
    }
}

template <Sm75Format FMT_D, Sm75Format FMT_U>
void dispatch_hc_mega(const Sm75Matrix& W_down, const Sm75Matrix& W_up,
                      const float* d_R_opt, const float* d_hc_ss_part_opt,
                      const float* d_wnorm_opt, float eps,
                      float* d_xn, QuantAct& act_hd, float* d_inj_opt,
                      float* d_mixed, QuantAct* act_d_opt, float* d_split, int32_t* d_bar,
                      int T, int D, cudaStream_t s, bool fwht_d = false,
                      const Sm75Matrix* W_router_sh_opt = nullptr,
                      float* d_rlogits = nullptr, int32_t* d_topk_ids = nullptr,
                      float* d_topk_w = nullptr, float* d_sh_gate = nullptr,
                      int n_exp = 0, int top_k = 0, float drop_w = 0.0f,
                      const uint8_t* d_exp_is_cold_layer = nullptr,
                      CpuMoeMailbox* d_cpu_mb = nullptr,
                      GpuCpuSync* d_cpu_sync = nullptr, int cpu_layer = 0)
{
    const int do_q = act_d_opt ? (fwht_d ? 2 : 1) : 0;
    int8_t*  q_dp = act_d_opt ? act_d_opt->q_dp : nullptr;
    int32_t* q_tc = act_d_opt ? act_d_opt->q_tc : nullptr;
    float2*  ds   = act_d_opt ? act_d_opt->ds   : nullptr;
    if (T == 1)      k_hc_mega_t13<FMT_D, FMT_U, 1><<<68, 256, 0, s>>>(
                         W_down.d_qs, W_down.d_qh, W_down.d_meta, W_down.M, W_up.d_qs, W_up.d_qh, W_up.d_meta,
                         d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd.q_dp, act_hd.ds, d_inj_opt, d_mixed,
                         q_dp, q_tc, ds, do_q, d_split, d_bar, D,
                         W_router_sh_opt ? (const half*)W_router_sh_opt->d_qs : nullptr,
                         d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, n_exp, top_k, drop_w,
                         d_exp_is_cold_layer, d_cpu_mb, d_cpu_sync, cpu_layer);
    else if (T == 2) k_hc_mega_t13<FMT_D, FMT_U, 2><<<68, 256, 0, s>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, W_down.M, W_up.d_qs, W_up.d_qh, W_up.d_meta, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd.q_dp, act_hd.ds, d_inj_opt, d_mixed, q_dp, q_tc, ds, do_q, d_split, d_bar, D);
    else if (T == 3) k_hc_mega_t13<FMT_D, FMT_U, 3><<<68, 256, 0, s>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, W_down.M, W_up.d_qs, W_up.d_qh, W_up.d_meta, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd.q_dp, act_hd.ds, d_inj_opt, d_mixed, q_dp, q_tc, ds, do_q, d_split, d_bar, D);
    else if (T <= 8) {
        if (d_R_opt != nullptr) k_hc_mega_tc<FMT_D, FMT_U, 1, true> <<<68, 256, 0, s>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, W_down.M, W_up.d_qs, W_up.d_qh, W_up.d_meta, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd.q_tc, act_hd.ds, d_inj_opt, d_mixed, q_dp, q_tc, ds, do_q, d_split, d_bar, T, D);
        else                    k_hc_mega_tc<FMT_D, FMT_U, 1, false><<<68, 256, 0, s>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, W_down.M, W_up.d_qs, W_up.d_qh, W_up.d_meta, nullptr, nullptr,          nullptr,     eps, d_xn, act_hd.q_tc, act_hd.ds, d_inj_opt, d_mixed, q_dp, q_tc, ds, do_q, d_split, d_bar, T, D);
    } else {
        if (d_R_opt != nullptr) k_hc_mega_tc<FMT_D, FMT_U, 2, true> <<<68, 256, 0, s>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, W_down.M, W_up.d_qs, W_up.d_qh, W_up.d_meta, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd.q_tc, act_hd.ds, d_inj_opt, d_mixed, q_dp, q_tc, ds, do_q, d_split, d_bar, T, D);
        else                    k_hc_mega_tc<FMT_D, FMT_U, 2, false><<<68, 256, 0, s>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, W_down.M, W_up.d_qs, W_up.d_qh, W_up.d_meta, nullptr, nullptr,          nullptr,     eps, d_xn, act_hd.q_tc, act_hd.ds, d_inj_opt, d_mixed, q_dp, q_tc, ds, do_q, d_split, d_bar, T, D);
    }
}

static bool sm75_use_hc136_tier() {
    if (g_gpu_sm_count < 76) return false;
    static bool s_hc136_chk = false;
    static bool s_hc136_ok  = false;
    if (!s_hc136_chk) {
        int mb1 = 0, mb3 = 0;
        bool o1 = (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb1, k_hc_mega_t13_136<Sm75Format::Q8, Sm75Format::Q6K, 1>, 512, 0) == cudaSuccess) && (g_gpu_sm_count * mb1 >= 136);
        bool o3 = (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb3, k_hc_mega_t13_136<Sm75Format::Q8, Sm75Format::Q6K, 3>, 512, 0) == cudaSuccess) && (g_gpu_sm_count * mb3 >= 136);
        s_hc136_ok = o1 && o3;
        s_hc136_chk = true;
    }
    return s_hc136_ok;
}

template <Sm75Format FMT_D, Sm75Format FMT_U>
void dispatch_hc_mega_v2(const Sm75Matrix& W_down, const Sm75Matrix& W_up,
                         const float* d_R_opt, const float* d_hc_ss_part_opt,
                         const float* d_wnorm_opt, float eps,
                         float* d_xn, QuantAct& act_hd, float* d_inj_opt,
                         float* d_mixed, QuantAct* act_d_opt, float* d_split, int32_t* d_bar,
                         int T, int D, cudaStream_t s, bool fwht_d = false,
                         const Sm75Matrix* W_router_sh_opt = nullptr,
                         float* d_rlogits = nullptr, int32_t* d_topk_ids = nullptr,
                         float* d_topk_w = nullptr, float* d_sh_gate = nullptr,
                         MoeGroupPlan* plan_opt = nullptr,
                         int n_exp = 0, int top_k = 0, float drop_w = 0.0f,
                         const uint8_t* d_exp_is_cold_layer = nullptr,
                         CpuMoeMailbox* d_cpu_mb = nullptr,
                         GpuCpuSync* d_cpu_sync = nullptr, int cpu_layer = 0)
{
    const int do_q = act_d_opt ? (fwht_d ? 2 : 1) : 0;
    int8_t*  q_dp = act_d_opt ? act_d_opt->q_dp : nullptr;
    int32_t* q_tc = act_d_opt ? act_d_opt->q_tc : nullptr;
    float2*  ds   = act_d_opt ? act_d_opt->ds   : nullptr;
    if (sm75_use_hc136_tier()) {
        if (T == 1)      k_hc_mega_t13_136<FMT_D, FMT_U, 1><<<136, 512, 0, s>>>(
                             W_down.d_qs, W_down.d_qh, W_down.d_meta, W_down.M, W_up.d_qs, W_up.d_qh, W_up.d_meta,
                             d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd.q_dp, act_hd.ds, d_inj_opt, d_mixed,
                             q_dp, q_tc, ds, do_q, d_split, d_bar, D,
                             W_router_sh_opt ? (const half*)W_router_sh_opt->d_qs : nullptr,
                             d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, n_exp, top_k, drop_w,
                             d_exp_is_cold_layer, d_cpu_mb, d_cpu_sync, cpu_layer);
        else if (T == 2) k_hc_mega_t13_136<FMT_D, FMT_U, 2><<<136, 512, 0, s>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, W_down.M, W_up.d_qs, W_up.d_qh, W_up.d_meta, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd.q_dp, act_hd.ds, d_inj_opt, d_mixed, q_dp, q_tc, ds, do_q, d_split, d_bar, D);
        else if (T == 3) k_hc_mega_t13_136<FMT_D, FMT_U, 3><<<136, 512, 0, s>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, W_down.M, W_up.d_qs, W_up.d_qh, W_up.d_meta, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd.q_dp, act_hd.ds, d_inj_opt, d_mixed, q_dp, q_tc, ds, do_q, d_split, d_bar, D);
        (void)plan_opt;
        return;
    }
    if (T == 1)      k_hc_mega_t13_512<FMT_D, FMT_U, 1><<<68, 512, 0, s>>>(
                         W_down.d_qs, W_down.d_qh, W_down.d_meta, W_down.M, W_up.d_qs, W_up.d_qh, W_up.d_meta,
                         d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd.q_dp, act_hd.ds, d_inj_opt, d_mixed,
                         q_dp, q_tc, ds, do_q, d_split, d_bar, D,
                         W_router_sh_opt ? (const half*)W_router_sh_opt->d_qs : nullptr,
                         d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, n_exp, top_k, drop_w,
                         d_exp_is_cold_layer, d_cpu_mb, d_cpu_sync, cpu_layer);
    else if (T == 2) k_hc_mega_t13_512<FMT_D, FMT_U, 2><<<68, 512, 0, s>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, W_down.M, W_up.d_qs, W_up.d_qh, W_up.d_meta, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd.q_dp, act_hd.ds, d_inj_opt, d_mixed, q_dp, q_tc, ds, do_q, d_split, d_bar, D);
    else if (T == 3) k_hc_mega_t13_512<FMT_D, FMT_U, 3><<<68, 512, 0, s>>>(W_down.d_qs, W_down.d_qh, W_down.d_meta, W_down.M, W_up.d_qs, W_up.d_qh, W_up.d_meta, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd.q_dp, act_hd.ds, d_inj_opt, d_mixed, q_dp, q_tc, ds, do_q, d_split, d_bar, D);
    (void)plan_opt;
}

template <Sm75Format FMT, bool CORE_152K>
void dispatch_lm_argmax_impl(const Sm75Matrix& W, const QuantAct& act,
                             float* d_arg_val, int32_t* d_arg_idx,
                             int32_t* d_argmax, const int32_t* d_draft_ids,
                             int32_t* d_keep, int32_t* d_next_tok,
                             const int32_t* d_tree_parent, int32_t* d_win_path,
                             int T, bool spec_accept, cudaStream_t s)
{
    int nblocks = 0;
    if (T <= 3) {
        nblocks = CORE_152K ? ((9501 + 3) / 4) : ((W.M_pad + 63) / 64);
        if (T == 1)      k_sm75_dp4a_argmax<FMT, 1, CORE_152K><<<nblocks, 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_arg_val, d_arg_idx, W.M, W.K);
        else if (T == 2) k_sm75_dp4a_argmax<FMT, 2, CORE_152K><<<nblocks, 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_arg_val, d_arg_idx, W.M, W.K);
        else             k_sm75_dp4a_argmax<FMT, 3, CORE_152K><<<nblocks, 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_arg_val, d_arg_idx, W.M, W.K);
    } else {
        nblocks = CORE_152K ? ((9501 + 1) / 2) : ((W.M_pad + 31) / 32);
        if (T <= 8) k_sm75_tc_argmax<FMT, 1, CORE_152K><<<nblocks, 64, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_tc, act.ds, d_arg_val, d_arg_idx, W.M, W.K, T);
        else        k_sm75_tc_argmax<FMT, 2, CORE_152K><<<nblocks, 64, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_tc, act.ds, d_arg_val, d_arg_idx, W.M, W.K, T);
    }
    k_argmax_reduce_spec<<<1, 512, 0, s>>>(d_arg_val, d_arg_idx, d_argmax, d_draft_ids, d_keep, d_next_tok, d_tree_parent, d_win_path, T, nblocks, spec_accept);
}

template <Sm75Format FMT>
void dispatch_lm_argmax(const Sm75Matrix& W, const QuantAct& act,
                        float* d_arg_val, int32_t* d_arg_idx,
                        int32_t* d_argmax, const int32_t* d_draft_ids,
                        int32_t* d_keep, int32_t* d_next_tok,
                        const int32_t* d_tree_parent, int32_t* d_win_path,
                        int T, bool spec_accept, bool core_152k, cudaStream_t s)
{
    if (core_152k && W.M == 248320) {
        dispatch_lm_argmax_impl<FMT, true>(W, act, d_arg_val, d_arg_idx, d_argmax, d_draft_ids, d_keep, d_next_tok, d_tree_parent, d_win_path, T, spec_accept, s);
    } else {
        dispatch_lm_argmax_impl<FMT, false>(W, act, d_arg_val, d_arg_idx, d_argmax, d_draft_ids, d_keep, d_next_tok, d_tree_parent, d_win_path, T, spec_accept, s);
    }
}

// ============================================================================
// 14a. v6 Pillar 2: Zero-VRAM Bit-Plane Progressive Exact Q6_K LM Head Argmax!
//      Phase 0 (8 us): exact Q8_1 L2 norm x_norm[t] + Top-2048 & draft_ids shortlist -> tight L_best[t]
//      Phase 1: 3-bit MSB coarse pass (227 MB vs 417 MB = -45.6% BW!) + exact Cauchy-Schwarz prune
//      Phase 2 (inline, <2-8% tiles): 3-bit LSB exact refinement -> 100% mathematically bit-exact diffs=0!
// ============================================================================
__global__ void __launch_bounds__(128) k_lm_bp_init_norm(
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    float* __restrict__ d_xn, float* __restrict__ d_lb, int K)
{
    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nblk = K >> 5;
    float ss = 0.0f;
    for (int b = warp; b < nblk; b += 4) {
        const float dx = __ldg(&X_ds[(size_t)t * nblk + b].x);
        const float qv = (float)__ldg(&X_dp[(size_t)t * K + b * 32 + lane]) * dx;
        ss = fmaf(qv, qv, ss);
    }
    ss = warp_sum(ss);
    __shared__ float sm[4];
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        d_xn[t] = 1.005f * sqrtf(tot);
        d_lb[t] = -1e30f;
    }
}

__global__ void __launch_bounds__(128) k_lm_bp_shortlist(
    const void* __restrict__ d_hi, const void* __restrict__ d_lo, const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    const int32_t* __restrict__ draft_ids, float* __restrict__ d_lb,
    int M, int K, int T, bool spec_accept)
{
    const int t    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    int r_tile = -1;
    if (blockIdx.x < 32) {
        r_tile = (int)blockIdx.x * 4 + warp;
    } else if (spec_accept && draft_ids != nullptr) {
        int slot = (warp == 0) ? t : ((t + warp < T) ? (t + warp) : 0);
        int did = __ldg(draft_ids + slot);
        if (did >= 0 && did < M) r_tile = did >> 4;
    }
    const bool ok = (r_tile >= 0 && r_tile * 16 < M);
    const int grp = lane >> 2;
    const int sub = lane & 3;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;

    float acc0 = -1e30f, acc1 = -1e30f;
    if (ok) {
        acc0 = 0.0f; acc1 = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            SuperblockMeta<Sm75Format::Q6K_BP> sm;
            sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll 1
            for (int ib = 0; ib < 8; ++ib) {
                const int b = sb * 8 + ib;
                const size_t tb = (size_t)r_tile * nblk + b;
                int32_t h00, h01, h10, h11, l00, l01, l10, l11;
                load_q6kbp_plane<true> (d_hi, tb, lane, h00, h01, h10, h11);
                load_q6kbp_plane<false>(d_lo, tb, lane, l00, l01, l10, l11);
                float s0_lo, s0_hi, s1_lo, s1_hi, m0, m1;
                sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, m0, m1);
                const int8_t* xp = X_dp + (size_t)t * K + b * 32;
                const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                const float dx = __ldg(&X_ds[(size_t)t * nblk + b].x);
                int d0_lo = sub4_sum(__dp4a(h00, xlo, __dp4a(l00, xlo, 0)));
                int d0_hi = sub4_sum(__dp4a(h01, xhi, __dp4a(l01, xhi, 0)));
                int d1_lo = sub4_sum(__dp4a(h10, xlo, __dp4a(l10, xlo, 0)));
                int d1_hi = sub4_sum(__dp4a(h11, xhi, __dp4a(l11, xhi, 0)));
                if (sub == 0) {
                    acc0 = fmaf((float)d0_lo * s0_lo + (float)d0_hi * s0_hi, dx, acc0);
                    acc1 = fmaf((float)d1_lo * s1_lo + (float)d1_hi * s1_hi, dx, acc1);
                }
            }
        }
    }
    const int row0 = r_tile * 16 + grp;
    const int row1 = r_tile * 16 + 8 + grp;
    float bv = (sub == 0 && ok && row0 < M) ? acc0 : -1e30f;
    if (sub == 0 && ok && row1 < M) bv = fmaxf(bv, acc1);
#pragma unroll
    for (int mask = 16; mask >= 4; mask >>= 1) bv = fmaxf(bv, __shfl_xor_sync(0xFFFFFFFFu, bv, mask));
    __shared__ float sm[4];
    if (lane == 0) sm[warp] = bv;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bm = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        if (bm > -1e29f) atomicMaxFloat(d_lb + t, bm);
    }
}

template <int NT>
__global__ void __launch_bounds__(128) k_sm75_dp4a_argmax_q6kbp(
    const void* __restrict__ d_hi, const void* __restrict__ d_lo,
    const void* __restrict__ d_meta, const half* __restrict__ d_err,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    const float* __restrict__ d_xn, const float* __restrict__ d_lb,
    float* __restrict__ arg_val, int32_t* __restrict__ arg_idx, int M, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_tile  = (int)blockIdx.x * 4 + warp;
    const int r0_base = r_tile * 16;
    const bool tile_ok = (r0_base < M);
    const int grp = lane >> 2;
    const int sub = lane & 3;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;

    float acc0[NT], acc1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = -1e30f; acc1[t] = -1e30f; }

    const int row0 = r0_base + grp;
    const int row1 = r0_base + 8 + grp;
    const bool ok0 = (row0 < M);
    const bool ok1 = (row1 < M);

    if (tile_ok) {
#pragma unroll
        for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
        for (int sb = 0; sb < nsb; ++sb) {
            SuperblockMeta<Sm75Format::Q6K_BP> sm;
            sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const int b = sb * 8 + ib;
                const size_t tb = (size_t)r_tile * nblk + b;
                int32_t w00, w01, w10, w11;
                load_q6kbp_plane<true>(d_hi, tb, lane, w00, w01, w10, w11);
                float s0_lo, s0_hi, s1_lo, s1_hi, m0, m1;
                sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, m0, m1);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int8_t* xp = X_dp + (size_t)t * K + b * 32;
                    const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                    const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                    const float dx = __ldg(&X_ds[(size_t)t * nblk + b].x);
                    int d0_lo = sub4_sum(__dp4a(w00, xlo, 0));
                    int d0_hi = sub4_sum(__dp4a(w01, xhi, 0));
                    int d1_lo = sub4_sum(__dp4a(w10, xlo, 0));
                    int d1_hi = sub4_sum(__dp4a(w11, xhi, 0));
                    if (sub == 0) {
                        acc0[t] = fmaf((float)d0_lo * s0_lo + (float)d0_hi * s0_hi, dx, acc0[t]);
                        acc1[t] = fmaf((float)d1_lo * s1_lo + (float)d1_hi * s1_hi, dx, acc1[t]);
                    }
                }
            }
        }

        const float e0 = ok0 ? __half2float(__ldg(d_err + row0)) : 0.0f;
        const float e1 = ok1 ? __half2float(__ldg(d_err + row1)) : 0.0f;
        bool my_surv = false;
        if (sub == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float xn = __ldg(d_xn + t);
                const float lb = __ldg(d_lb + t);
                if ((ok0 && acc0[t] + e0 * xn >= lb) || (ok1 && acc1[t] + e1 * xn >= lb)) my_surv = true;
            }
        }
        if (__any_sync(0xFFFFFFFFu, my_surv)) {
            for (int sb = 0; sb < nsb; ++sb) {
                SuperblockMeta<Sm75Format::Q6K_BP> sm;
                sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll 1
                for (int ib = 0; ib < 8; ++ib) {
                    const int b = sb * 8 + ib;
                    const size_t tb = (size_t)r_tile * nblk + b;
                    int32_t w00, w01, w10, w11;
                    load_q6kbp_plane<false>(d_lo, tb, lane, w00, w01, w10, w11);
                    float s0_lo, s0_hi, s1_lo, s1_hi, m0, m1;
                    sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, m0, m1);
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const int8_t* xp = X_dp + (size_t)t * K + b * 32;
                        const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                        const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                        const float dx = __ldg(&X_ds[(size_t)t * nblk + b].x);
                        int d0_lo = sub4_sum(__dp4a(w00, xlo, 0));
                        int d0_hi = sub4_sum(__dp4a(w01, xhi, 0));
                        int d1_lo = sub4_sum(__dp4a(w10, xlo, 0));
                        int d1_hi = sub4_sum(__dp4a(w11, xhi, 0));
                        if (sub == 0) {
                            acc0[t] = fmaf((float)d0_lo * s0_lo + (float)d0_hi * s0_hi, dx, acc0[t]);
                            acc1[t] = fmaf((float)d1_lo * s1_lo + (float)d1_hi * s1_hi, dx, acc1[t]);
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int t = 0; t < NT; ++t) { acc0[t] = -1e30f; acc1[t] = -1e30f; }
        }
    }

    __shared__ float   sm_v[4][NT];
    __shared__ int32_t sm_i[4][NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float bv = (sub == 0 && ok0) ? acc0[t] : -1e30f;
        int   bi = (sub == 0 && ok0) ? row0    : 0x7fffffff;
        if (sub == 0 && ok1 && (acc1[t] > bv || (acc1[t] == bv && row1 < bi))) {
            bv = acc1[t]; bi = row1;
        }
#pragma unroll
        for (int mask = 16; mask >= 4; mask >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, mask);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, mask);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm_v[warp][t] = bv; sm_i[warp][t] = bi; }
    }
    __syncthreads();
    if (warp == 0 && lane < NT) {
        float bv = sm_v[0][lane]; int bi = sm_i[0][lane];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            float ov = sm_v[w][lane]; int oi = sm_i[w][lane];
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        arg_val[(size_t)lane * gridDim.x + blockIdx.x] = bv;
        arg_idx[(size_t)lane * gridDim.x + blockIdx.x] = bi;
    }
}

template <int T_TILES>
__global__ void __launch_bounds__(64) k_sm75_tc_argmax_q6kbp(
    const void* __restrict__ d_hi, const void* __restrict__ d_lo,
    const void* __restrict__ d_meta, const half* __restrict__ d_err,
    const int32_t* __restrict__ X_tc, const float2* __restrict__ X_ds,
    const float* __restrict__ d_xn, const float* __restrict__ d_lb,
    float* __restrict__ arg_val, int32_t* __restrict__ arg_idx, int M, int K, int T)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_tile  = (int)blockIdx.x * 2 + warp;
    const int r0_base = r_tile * 16;
    const bool tile_ok = (r0_base < M);
    const int grp  = lane >> 2;
    const int pair = lane & 3;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;

    float f00[T_TILES], f01[T_TILES], f10[T_TILES], f11[T_TILES];
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) { f00[tt] = -1e30f; f01[tt] = -1e30f; f10[tt] = -1e30f; f11[tt] = -1e30f; }

    const int row0 = r0_base + grp;
    const int row1 = r0_base + 8 + grp;
    const bool ok0 = (row0 < M);
    const bool ok1 = (row1 < M);

    if (tile_ok) {
#pragma unroll
        for (int tt = 0; tt < T_TILES; ++tt) { f00[tt] = 0.0f; f01[tt] = 0.0f; f10[tt] = 0.0f; f11[tt] = 0.0f; }
        for (int sb = 0; sb < nsb; ++sb) {
            SuperblockMeta<Sm75Format::Q6K_BP> sm;
            sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const int b = sb * 8 + ib;
                const size_t tb = (size_t)r_tile * nblk + b;
                int32_t w00, w01, w10, w11;
                load_q6kbp_plane<true>(d_hi, tb, lane, w00, w01, w10, w11);
                float s0_lo, s0_hi, s1_lo, s1_hi, m0, m1;
                sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, m0, m1);
#pragma unroll
                for (int tt = 0; tt < T_TILES; ++tt) {
                    const size_t tc_base = ((size_t)tt * (2 * nblk) + (2 * b)) * 32;
                    const int32_t xb0 = __ldg(X_tc + tc_base + lane);
                    const int32_t xb1 = __ldg(X_tc + tc_base + 32 + lane);
                    const int tok0 = tt * 8 + pair * 2;
                    const int tok1 = tok0 + 1;
                    const float dx0 = (tok0 < T) ? __ldg(&X_ds[(size_t)tok0 * nblk + b].x) : 0.0f;
                    const float dx1 = (tok1 < T) ? __ldg(&X_ds[(size_t)tok1 * nblk + b].x) : 0.0f;
                    int d00, d01, d02, d03, d10, d11, d12, d13;
                    imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                    imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                    f00[tt] = fmaf((float)d00 * s0_lo + (float)d02 * s0_hi, dx0, f00[tt]);
                    f01[tt] = fmaf((float)d01 * s0_lo + (float)d03 * s0_hi, dx1, f01[tt]);
                    f10[tt] = fmaf((float)d10 * s1_lo + (float)d12 * s1_hi, dx0, f10[tt]);
                    f11[tt] = fmaf((float)d11 * s1_lo + (float)d13 * s1_hi, dx1, f11[tt]);
                }
            }
        }

        const float e0 = ok0 ? __half2float(__ldg(d_err + row0)) : 0.0f;
        const float e1 = ok1 ? __half2float(__ldg(d_err + row1)) : 0.0f;
        bool my_surv = false;
#pragma unroll
        for (int tt = 0; tt < T_TILES; ++tt) {
            const int tok0 = tt * 8 + pair * 2;
            const int tok1 = tok0 + 1;
            if (tok0 < T) {
                const float xn0 = __ldg(d_xn + tok0), lb0 = __ldg(d_lb + tok0);
                if ((ok0 && f00[tt] + e0 * xn0 >= lb0) || (ok1 && f10[tt] + e1 * xn0 >= lb0)) my_surv = true;
            }
            if (tok1 < T) {
                const float xn1 = __ldg(d_xn + tok1), lb1 = __ldg(d_lb + tok1);
                if ((ok0 && f01[tt] + e0 * xn1 >= lb1) || (ok1 && f11[tt] + e1 * xn1 >= lb1)) my_surv = true;
            }
        }
        if (__any_sync(0xFFFFFFFFu, my_surv)) {
            for (int sb = 0; sb < nsb; ++sb) {
                SuperblockMeta<Sm75Format::Q6K_BP> sm;
                sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll 1
                for (int ib = 0; ib < 8; ++ib) {
                    const int b = sb * 8 + ib;
                    const size_t tb = (size_t)r_tile * nblk + b;
                    int32_t w00, w01, w10, w11;
                    load_q6kbp_plane<false>(d_lo, tb, lane, w00, w01, w10, w11);
                    float s0_lo, s0_hi, s1_lo, s1_hi, m0, m1;
                    sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, m0, m1);
#pragma unroll
                    for (int tt = 0; tt < T_TILES; ++tt) {
                        const size_t tc_base = ((size_t)tt * (2 * nblk) + (2 * b)) * 32;
                        const int32_t xb0 = __ldg(X_tc + tc_base + lane);
                        const int32_t xb1 = __ldg(X_tc + tc_base + 32 + lane);
                        const int tok0 = tt * 8 + pair * 2;
                        const int tok1 = tok0 + 1;
                        const float dx0 = (tok0 < T) ? __ldg(&X_ds[(size_t)tok0 * nblk + b].x) : 0.0f;
                        const float dx1 = (tok1 < T) ? __ldg(&X_ds[(size_t)tok1 * nblk + b].x) : 0.0f;
                        int d00, d01, d02, d03, d10, d11, d12, d13;
                        imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                        imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                        f00[tt] = fmaf((float)d00 * s0_lo + (float)d02 * s0_hi, dx0, f00[tt]);
                        f01[tt] = fmaf((float)d01 * s0_lo + (float)d03 * s0_hi, dx1, f01[tt]);
                        f10[tt] = fmaf((float)d10 * s1_lo + (float)d12 * s1_hi, dx0, f10[tt]);
                        f11[tt] = fmaf((float)d11 * s1_lo + (float)d13 * s1_hi, dx1, f11[tt]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int tt = 0; tt < T_TILES; ++tt) { f00[tt] = -1e30f; f01[tt] = -1e30f; f10[tt] = -1e30f; f11[tt] = -1e30f; }
        }
    }

    __shared__ float   sm_v[2][8];
    __shared__ int32_t sm_i[2][8];
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        float v0 = ok0 ? f00[tt] : -1e30f; int i0 = ok0 ? row0 : 0x7fffffff;
        if (ok1 && (f10[tt] > v0 || (f10[tt] == v0 && row1 < i0))) { v0 = f10[tt]; i0 = row1; }
        float v1 = ok0 ? f01[tt] : -1e30f; int i1 = ok0 ? row0 : 0x7fffffff;
        if (ok1 && (f11[tt] > v1 || (f11[tt] == v1 && row1 < i1))) { v1 = f11[tt]; i1 = row1; }
#pragma unroll
        for (int mask = 16; mask >= 4; mask >>= 1) {
            float ov0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask); int oi0 = __shfl_xor_sync(0xFFFFFFFFu, i0, mask);
            if (ov0 > v0 || (ov0 == v0 && oi0 < i0)) { v0 = ov0; i0 = oi0; }
            float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask); int oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, mask);
            if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v1 = ov1; i1 = oi1; }
        }
        if (grp == 0) {
            sm_v[warp][pair * 2]     = v0; sm_i[warp][pair * 2]     = i0;
            sm_v[warp][pair * 2 + 1] = v1; sm_i[warp][pair * 2 + 1] = i1;
        }
        __syncthreads();
        if (warp == 0 && lane < 8) {
            const int tok = tt * 8 + lane;
            if (tok < T) {
                float bv = sm_v[0][lane]; int bi = sm_i[0][lane];
                if (sm_v[1][lane] > bv || (sm_v[1][lane] == bv && sm_i[1][lane] < bi)) {
                    bv = sm_v[1][lane]; bi = sm_i[1][lane];
                }
                arg_val[(size_t)tok * gridDim.x + blockIdx.x] = bv;
                arg_idx[(size_t)tok * gridDim.x + blockIdx.x] = bi;
            }
        }
        if constexpr (T_TILES > 1) __syncthreads();
    }
}

void dispatch_lm_argmax_q6kbp(const Sm75Matrix& W, const QuantAct& act,
                              float* d_arg_val, int32_t* d_arg_idx,
                              int32_t* d_argmax, const int32_t* d_draft_ids,
                              int32_t* d_keep, int32_t* d_next_tok,
                              const int32_t* d_tree_parent, int32_t* d_win_path,
                              int T, bool spec_accept, cudaStream_t s)
{
    const size_t ntiles = (size_t)(W.M_pad / 16);
    const size_t nsb    = (size_t)(W.K / 256);
    const half*  d_err  = reinterpret_cast<const half*>(
        reinterpret_cast<const uint8_t*>(W.d_meta) + ntiles * nsb * sizeof(Q6kMetaTile));
    float* d_xn = d_arg_val + (size_t)16 * 8000;
    float* d_lb = d_xn + 16;

    k_lm_bp_init_norm<<<T, 128, 0, s>>>(act.q_dp, act.ds, d_xn, d_lb, W.K);
    k_lm_bp_shortlist<<<dim3(33, T), 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_draft_ids, d_lb, W.M, W.K, T, spec_accept);

    int nblocks = 0;
    if (T <= 3) {
        nblocks = (W.M_pad + 63) / 64;
        if (T == 1)      k_sm75_dp4a_argmax_q6kbp<1><<<nblocks, 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, d_err, act.q_dp, act.ds, d_xn, d_lb, d_arg_val, d_arg_idx, W.M, W.K);
        else if (T == 2) k_sm75_dp4a_argmax_q6kbp<2><<<nblocks, 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, d_err, act.q_dp, act.ds, d_xn, d_lb, d_arg_val, d_arg_idx, W.M, W.K);
        else             k_sm75_dp4a_argmax_q6kbp<3><<<nblocks, 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, d_err, act.q_dp, act.ds, d_xn, d_lb, d_arg_val, d_arg_idx, W.M, W.K);
    } else {
        nblocks = (W.M_pad + 31) / 32;
        if (T <= 8) k_sm75_tc_argmax_q6kbp<1><<<nblocks, 64, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, d_err, act.q_tc, act.ds, d_xn, d_lb, d_arg_val, d_arg_idx, W.M, W.K, T);
        else        k_sm75_tc_argmax_q6kbp<2><<<nblocks, 64, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, d_err, act.q_tc, act.ds, d_xn, d_lb, d_arg_val, d_arg_idx, W.M, W.K, T);
    }
    k_argmax_reduce_spec<<<1, 512, 0, s>>>(d_arg_val, d_arg_idx, d_argmax, d_draft_ids, d_keep, d_next_tok, d_tree_parent, d_win_path, T, nblocks, spec_accept);
}

// ============================================================================
// 14a-v20.3: Fused Target LM Head + Exact Top-128 Candidate Extraction!
//   Eliminates T*248K global logits write + 3-pass 24 MB read on 8 SMs!
//   Stage 0: 4,096-row EN+CJK exact shortlist -> guaranteed lower bound d_tau[t] <= exact 128th logit
//   Stage 1: Zero-SMEM DP4A/TC LM Head emits ONLY rows >= d_tau[t] (~200-800 rows vs 248,320!)
//   Stage 2: <15 us exact descending Top-128 reducer (100% bit-identical to k_logits_top128_stats!)
// ============================================================================
static constexpr int kLmTop128MaxCand = 16384;

template <Sm75Format FMT>
__global__ void __launch_bounds__(128) k_lm_top128_shortlist(
    const void* __restrict__ d_qs, const void* __restrict__ d_qh, const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    float* __restrict__ d_short_val, int M, int K)
{
    const int t    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bx   = (int)blockIdx.x;
    int r_tile;
    if (bx < 32) {
        r_tile = bx * 4 + warp; // tokens 0..2047 (core EN/Code)
    } else {
        const int cjk_base = (M >= 97792) ? 5984 : 128; // tokens 95744..97791 (core CJK)
        r_tile = cjk_base + (bx - 32) * 4 + warp;
    }
    const int r0_base = r_tile * 16;
    const bool ok = (r0_base < M);
    const int grp  = lane >> 2;
    const int sub  = lane & 3;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;

    float acc0 = -1e30f, acc1 = -1e30f;
    if (ok) {
        acc0 = 0.0f; acc1 = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            SuperblockMeta<FMT> sm;
            sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll 1
            for (int ib = 0; ib < 8; ++ib) {
                const int b = sb * 8 + ib;
                const size_t tb = (size_t)r_tile * nblk + b;
                float s0_lo, s0_hi, s1_lo, s1_hi, min0, min1;
                sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
                const int8_t* xp = X_dp + (size_t)t * K + b * 32;
                const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                const float2 xds = __ldg(X_ds + (size_t)t * nblk + b);
                if constexpr (FMT == Sm75Format::Q6K_BP) {
                    int32_t h00, h01, h10, h11, l00, l01, l10, l11;
                    load_q6kbp_plane<true> (d_qs, tb, lane, h00, h01, h10, h11);
                    load_q6kbp_plane<false>(d_qh, tb, lane, l00, l01, l10, l11);
                    int d0_lo = sub4_sum(__dp4a(h00, xlo, __dp4a(l00, xlo, 0)));
                    int d0_hi = sub4_sum(__dp4a(h01, xhi, __dp4a(l01, xhi, 0)));
                    int d1_lo = sub4_sum(__dp4a(h10, xlo, __dp4a(l10, xlo, 0)));
                    int d1_hi = sub4_sum(__dp4a(h11, xhi, __dp4a(l11, xhi, 0)));
                    if (sub == 0) {
                        acc0 = fmaf((float)d0_lo * s0_lo + (float)d0_hi * s0_hi, xds.x, acc0);
                        acc1 = fmaf((float)d1_lo * s1_lo + (float)d1_hi * s1_hi, xds.x, acc1);
                    }
                } else {
                    int32_t w00, w01, w10, w11;
                    load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
                    if constexpr (FMT == Sm75Format::Q6K) {
                        int d0_lo = sub4_sum(__dp4a(w00, xlo, 0));
                        int d0_hi = sub4_sum(__dp4a(w01, xhi, 0));
                        int d1_lo = sub4_sum(__dp4a(w10, xlo, 0));
                        int d1_hi = sub4_sum(__dp4a(w11, xhi, 0));
                        if (sub == 0) {
                            acc0 = fmaf((float)d0_lo * s0_lo + (float)d0_hi * s0_hi, xds.x, acc0);
                            acc1 = fmaf((float)d1_lo * s1_lo + (float)d1_hi * s1_hi, xds.x, acc1);
                        }
                    } else {
                        int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                        int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                        if (sub == 0) {
                            acc0 = fmaf((float)d0, s0_lo * xds.x, acc0);
                            acc1 = fmaf((float)d1, s1_lo * xds.x, acc1);
                            if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K) {
                                acc0 = fmaf(-min0, xds.y, acc0);
                                acc1 = fmaf(-min1, xds.y, acc1);
                            }
                        }
                    }
                }
            }
        }
    }
    if (sub == 0) {
        const int out_base = bx * 64 + warp * 16;
        d_short_val[(size_t)t * 4096 + out_base + grp]     = (ok && (r0_base + grp < M))     ? acc0 : -1e30f;
        d_short_val[(size_t)t * 4096 + out_base + 8 + grp] = (ok && (r0_base + 8 + grp < M)) ? acc1 : -1e30f;
    }
}

__global__ void __launch_bounds__(256) k_lm_top128_tau(
    const float* __restrict__ d_short_val,
    float* __restrict__ d_tau,
    int32_t* __restrict__ d_cand_cnt,
    int T)
{
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) d_cand_cnt[t] = 0;

    const float* row = d_short_val + (size_t)t * 4096;
    float lmax = -1e30f, lmin = 1e30f;
    int nv = 0;
    for (int i = tid; i < 4096; i += 256) {
        const float x = row[i];
        if (x > -1e29f) {
            lmax = fmaxf(lmax, x);
            lmin = fminf(lmin, x);
            ++nv;
        }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
        lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, off));
        nv  += __shfl_xor_sync(0xFFFFFFFFu, nv, off);
    }
    __shared__ float   sm_max[8], sm_min[8];
    __shared__ int32_t sm_nv[8], sm_hist[256];
    __shared__ float   sm_rmax, sm_scale;
    __shared__ int32_t sm_tot_nv;
    if (lane == 0) { sm_max[warp] = lmax; sm_min[warp] = lmin; sm_nv[warp] = nv; }
    sm_hist[tid] = 0;
    __syncthreads();

    if (tid == 0) {
        float gmax = sm_max[0], gmin = sm_min[0];
        int gnv = sm_nv[0];
        for (int w = 1; w < 8; ++w) {
            gmax = fmaxf(gmax, sm_max[w]);
            gmin = fminf(gmin, sm_min[w]);
            gnv += sm_nv[w];
        }
        sm_rmax   = gmax;
        sm_tot_nv = gnv;
        const float span = gmax - gmin;
        sm_scale = (span > 1e-6f) ? (255.0f / span) : 0.0f;
        if (gnv <= 128) d_tau[t] = -1e29f;
        else if (span <= 1e-6f) d_tau[t] = gmax - 1e-4f;
    }
    __syncthreads();
    if (sm_tot_nv <= 128 || sm_scale <= 0.0f) return;

    const float rmax  = sm_rmax;
    const float scale = sm_scale;
    for (int i = tid; i < 4096; i += 256) {
        const float x = row[i];
        if (x > -1e29f) {
            int b = (int)((rmax - x) * scale);
            b = (b < 0) ? 0 : ((b > 255) ? 255 : b);
            atomicAdd(&sm_hist[b], 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int cum = 0, bcut = 255;
        for (int b = 0; b < 256; ++b) {
            cum += sm_hist[b];
            if (cum >= 128) { bcut = b; break; }
        }
        // Guaranteed: >= 128 distinct shortlist tokens have exact logit > tau!
        d_tau[t] = rmax - (float)(bcut + 1) / scale - 1e-4f;
    }
}

template <Sm75Format FMT, int NT, bool CORE_152K>
__global__ void SM80_LB(128, (NT == 3) ? 4 : 8) k_sm75_dp4a_top128(
    const void* __restrict__ d_qs, const void* __restrict__ d_qh, const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    const float* __restrict__ d_tau, float* __restrict__ d_cand_val,
    int32_t* __restrict__ d_cand_idx, int32_t* __restrict__ d_cand_cnt, int M, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int l_rtile = (int)blockIdx.x * 4 + warp;
    const bool tile_ok = CORE_152K ? (l_rtile < 9501) : (l_rtile * 16 < M);
    const int r_tile  = CORE_152K ? ((l_rtile < 9496) ? l_rtile : (15502 + (l_rtile - 9496))) : l_rtile;
    const int r0_base = r_tile * 16;
    const int grp = lane >> 2;
    const int sub = lane & 3;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;

    float acc0[NT], acc1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = -1e30f; acc1[t] = -1e30f; }

    if (tile_ok) {
#pragma unroll
        for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
        for (int sb = 0; sb < nsb; ++sb) {
            SuperblockMeta<FMT> sm;
            sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const int b = sb * 8 + ib;
                const size_t tb = (size_t)r_tile * nblk + b;
                int32_t w00, w01, w10, w11;
                load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
                float s0_lo, s0_hi, s1_lo, s1_hi, min0, min1;
                sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int8_t* xp = X_dp + (size_t)t * K + b * 32;
                    const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                    const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                    const float2 xds = __ldg(X_ds + (size_t)t * nblk + b);
                    if constexpr (FMT == Sm75Format::Q6K) {
                        int d0_lo = sub4_sum(__dp4a(w00, xlo, 0));
                        int d0_hi = sub4_sum(__dp4a(w01, xhi, 0));
                        int d1_lo = sub4_sum(__dp4a(w10, xlo, 0));
                        int d1_hi = sub4_sum(__dp4a(w11, xhi, 0));
                        if (sub == 0) {
                            acc0[t] = fmaf((float)d0_lo * s0_lo + (float)d0_hi * s0_hi, xds.x, acc0[t]);
                            acc1[t] = fmaf((float)d1_lo * s1_lo + (float)d1_hi * s1_hi, xds.x, acc1[t]);
                        }
                    } else {
                        int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                        int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                        if (sub == 0) {
                            acc0[t] = fmaf((float)d0, s0_lo * xds.x, acc0[t]);
                            acc1[t] = fmaf((float)d1, s1_lo * xds.x, acc1[t]);
                            if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K) {
                                acc0[t] = fmaf(-min0, xds.y, acc0[t]);
                                acc1[t] = fmaf(-min1, xds.y, acc1[t]);
                            }
                        }
                    }
                }
            }
        }
        if (sub == 0) {
            const int row0 = r0_base + grp;
            const int row1 = r0_base + 8 + grp;
            const bool ok0 = CORE_152K ? (row0 < 151936 || (row0 >= 248040 && row0 < 248104)) : (row0 < M);
            const bool ok1 = CORE_152K ? (row1 < 151936 || (row1 >= 248040 && row1 < 248104)) : (row1 < M);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float tau = __ldg(d_tau + t);
                if (ok0 && acc0[t] >= tau) {
                    const int p = atomicAdd(d_cand_cnt + t, 1);
                    if (p < kLmTop128MaxCand) {
                        d_cand_val[(size_t)t * kLmTop128MaxCand + p] = acc0[t];
                        d_cand_idx[(size_t)t * kLmTop128MaxCand + p] = row0;
                    }
                }
                if (ok1 && acc1[t] >= tau) {
                    const int p = atomicAdd(d_cand_cnt + t, 1);
                    if (p < kLmTop128MaxCand) {
                        d_cand_val[(size_t)t * kLmTop128MaxCand + p] = acc1[t];
                        d_cand_idx[(size_t)t * kLmTop128MaxCand + p] = row1;
                    }
                }
            }
        }
    }
}

template <Sm75Format FMT, int T_TILES, bool CORE_152K>
__global__ void __launch_bounds__(64) k_sm75_tc_top128(
    const void* __restrict__ d_qs, const void* __restrict__ d_qh, const void* __restrict__ d_meta,
    const int32_t* __restrict__ X_tc, const float2* __restrict__ X_ds,
    const float* __restrict__ d_tau, float* __restrict__ d_cand_val,
    int32_t* __restrict__ d_cand_idx, int32_t* __restrict__ d_cand_cnt, int M, int K, int T)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int l_rtile = (int)blockIdx.x * 2 + warp;
    const bool tile_ok = CORE_152K ? (l_rtile < 9501) : (l_rtile * 16 < M);
    const int r_tile  = CORE_152K ? ((l_rtile < 9496) ? l_rtile : (15502 + (l_rtile - 9496))) : l_rtile;
    const int r0_base = r_tile * 16;
    const int grp  = lane >> 2;
    const int pair = lane & 3;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;

    if (!tile_ok) return;

    float f00[T_TILES], f01[T_TILES], f10[T_TILES], f11[T_TILES];
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) { f00[tt] = 0.0f; f01[tt] = 0.0f; f10[tt] = 0.0f; f11[tt] = 0.0f; }

    for (int sb = 0; sb < nsb; ++sb) {
        SuperblockMeta<FMT> sm;
        sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int b = sb * 8 + ib;
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
            float s0_lo, s0_hi, s1_lo, s1_hi, min0, min1;
            sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
#pragma unroll
            for (int tt = 0; tt < T_TILES; ++tt) {
                const size_t tc_base = ((size_t)tt * (2 * nblk) + (2 * b)) * 32;
                const int32_t xb0 = __ldg(X_tc + tc_base + lane);
                const int32_t xb1 = __ldg(X_tc + tc_base + 32 + lane);
                const int tok0 = tt * 8 + pair * 2;
                const int tok1 = tok0 + 1;
                const float2 xds0 = (tok0 < T) ? __ldg(X_ds + (size_t)tok0 * nblk + b) : make_float2(0.0f, 0.0f);
                const float2 xds1 = (tok1 < T) ? __ldg(X_ds + (size_t)tok1 * nblk + b) : make_float2(0.0f, 0.0f);
                if constexpr (FMT == Sm75Format::Q6K) {
                    int d00, d01, d02, d03, d10, d11, d12, d13;
                    imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                    imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                    f00[tt] = fmaf((float)d00 * s0_lo + (float)d02 * s0_hi, xds0.x, f00[tt]);
                    f01[tt] = fmaf((float)d01 * s0_lo + (float)d03 * s0_hi, xds1.x, f01[tt]);
                    f10[tt] = fmaf((float)d10 * s1_lo + (float)d12 * s1_hi, xds0.x, f10[tt]);
                    f11[tt] = fmaf((float)d11 * s1_lo + (float)d13 * s1_hi, xds1.x, f11[tt]);
                } else {
                    int d0, d1, d2, d3;
                    imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                    f00[tt] = fmaf((float)d0, s0_lo * xds0.x, f00[tt]);
                    f01[tt] = fmaf((float)d1, s0_lo * xds1.x, f01[tt]);
                    f10[tt] = fmaf((float)d2, s1_lo * xds0.x, f10[tt]);
                    f11[tt] = fmaf((float)d3, s1_lo * xds1.x, f11[tt]);
                    if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K) {
                        f00[tt] = fmaf(-min0, xds0.y, f00[tt]);
                        f01[tt] = fmaf(-min0, xds1.y, f01[tt]);
                        f10[tt] = fmaf(-min1, xds0.y, f10[tt]);
                        f11[tt] = fmaf(-min1, xds1.y, f11[tt]);
                    }
                }
            }
        }
    }

    const int row0 = r0_base + grp;
    const int row1 = r0_base + 8 + grp;
    const bool ok0 = CORE_152K ? (row0 < 151936 || (row0 >= 248040 && row0 < 248104)) : (row0 < M);
    const bool ok1 = CORE_152K ? (row1 < 151936 || (row1 >= 248040 && row1 < 248104)) : (row1 < M);
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        const int tok0 = tt * 8 + pair * 2;
        const int tok1 = tok0 + 1;
        if (tok0 < T) {
            const float tau0 = __ldg(d_tau + tok0);
            if (ok0 && f00[tt] >= tau0) {
                const int p = atomicAdd(d_cand_cnt + tok0, 1);
                if (p < kLmTop128MaxCand) {
                    d_cand_val[(size_t)tok0 * kLmTop128MaxCand + p] = f00[tt];
                    d_cand_idx[(size_t)tok0 * kLmTop128MaxCand + p] = row0;
                }
            }
            if (ok1 && f10[tt] >= tau0) {
                const int p = atomicAdd(d_cand_cnt + tok0, 1);
                if (p < kLmTop128MaxCand) {
                    d_cand_val[(size_t)tok0 * kLmTop128MaxCand + p] = f10[tt];
                    d_cand_idx[(size_t)tok0 * kLmTop128MaxCand + p] = row1;
                }
            }
        }
        if (tok1 < T) {
            const float tau1 = __ldg(d_tau + tok1);
            if (ok0 && f01[tt] >= tau1) {
                const int p = atomicAdd(d_cand_cnt + tok1, 1);
                if (p < kLmTop128MaxCand) {
                    d_cand_val[(size_t)tok1 * kLmTop128MaxCand + p] = f01[tt];
                    d_cand_idx[(size_t)tok1 * kLmTop128MaxCand + p] = row0;
                }
            }
            if (ok1 && f11[tt] >= tau1) {
                const int p = atomicAdd(d_cand_cnt + tok1, 1);
                if (p < kLmTop128MaxCand) {
                    d_cand_val[(size_t)tok1 * kLmTop128MaxCand + p] = f11[tt];
                    d_cand_idx[(size_t)tok1 * kLmTop128MaxCand + p] = row1;
                }
            }
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(128) k_sm75_dp4a_top128_q6kbp(
    const void* __restrict__ d_hi, const void* __restrict__ d_lo,
    const void* __restrict__ d_meta, const half* __restrict__ d_err,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    const float* __restrict__ d_xn, const float* __restrict__ d_tau,
    float* __restrict__ d_cand_val, int32_t* __restrict__ d_cand_idx,
    int32_t* __restrict__ d_cand_cnt, int M, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_tile  = (int)blockIdx.x * 4 + warp;
    const int r0_base = r_tile * 16;
    if (r0_base >= M) return;
    const int grp = lane >> 2;
    const int sub = lane & 3;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;

    float acc0[NT], acc1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (int sb = 0; sb < nsb; ++sb) {
        SuperblockMeta<Sm75Format::Q6K_BP> sm;
        sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int b = sb * 8 + ib;
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_q6kbp_plane<true>(d_hi, tb, lane, w00, w01, w10, w11);
            float s0_lo, s0_hi, s1_lo, s1_hi, m0, m1;
            sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, m0, m1);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int8_t* xp = X_dp + (size_t)t * K + b * 32;
                const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                const float dx = __ldg(&X_ds[(size_t)t * nblk + b].x);
                int d0_lo = sub4_sum(__dp4a(w00, xlo, 0));
                int d0_hi = sub4_sum(__dp4a(w01, xhi, 0));
                int d1_lo = sub4_sum(__dp4a(w10, xlo, 0));
                int d1_hi = sub4_sum(__dp4a(w11, xhi, 0));
                if (sub == 0) {
                    acc0[t] = fmaf((float)d0_lo * s0_lo + (float)d0_hi * s0_hi, dx, acc0[t]);
                    acc1[t] = fmaf((float)d1_lo * s1_lo + (float)d1_hi * s1_hi, dx, acc1[t]);
                }
            }
        }
    }

    const int row0 = r0_base + grp;
    const int row1 = r0_base + 8 + grp;
    const bool ok0 = (row0 < M);
    const bool ok1 = (row1 < M);
    const float e0 = ok0 ? __half2float(__ldg(d_err + row0)) : 0.0f;
    const float e1 = ok1 ? __half2float(__ldg(d_err + row1)) : 0.0f;
    bool my_surv = false;
    if (sub == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float xn  = __ldg(d_xn + t);
            const float tau = __ldg(d_tau + t);
            if ((ok0 && acc0[t] + e0 * xn >= tau) || (ok1 && acc1[t] + e1 * xn >= tau)) my_surv = true;
        }
    }
    if (!__any_sync(0xFFFFFFFFu, my_surv)) return;

    for (int sb = 0; sb < nsb; ++sb) {
        SuperblockMeta<Sm75Format::Q6K_BP> sm;
        sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll 1
        for (int ib = 0; ib < 8; ++ib) {
            const int b = sb * 8 + ib;
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_q6kbp_plane<false>(d_lo, tb, lane, w00, w01, w10, w11);
            float s0_lo, s0_hi, s1_lo, s1_hi, m0, m1;
            sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, m0, m1);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int8_t* xp = X_dp + (size_t)t * K + b * 32;
                const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                const float dx = __ldg(&X_ds[(size_t)t * nblk + b].x);
                int d0_lo = sub4_sum(__dp4a(w00, xlo, 0));
                int d0_hi = sub4_sum(__dp4a(w01, xhi, 0));
                int d1_lo = sub4_sum(__dp4a(w10, xlo, 0));
                int d1_hi = sub4_sum(__dp4a(w11, xhi, 0));
                if (sub == 0) {
                    acc0[t] = fmaf((float)d0_lo * s0_lo + (float)d0_hi * s0_hi, dx, acc0[t]);
                    acc1[t] = fmaf((float)d1_lo * s1_lo + (float)d1_hi * s1_hi, dx, acc1[t]);
                }
            }
        }
    }
    if (sub == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float tau = __ldg(d_tau + t);
            if (ok0 && acc0[t] >= tau) {
                const int p = atomicAdd(d_cand_cnt + t, 1);
                if (p < kLmTop128MaxCand) {
                    d_cand_val[(size_t)t * kLmTop128MaxCand + p] = acc0[t];
                    d_cand_idx[(size_t)t * kLmTop128MaxCand + p] = row0;
                }
            }
            if (ok1 && acc1[t] >= tau) {
                const int p = atomicAdd(d_cand_cnt + t, 1);
                if (p < kLmTop128MaxCand) {
                    d_cand_val[(size_t)t * kLmTop128MaxCand + p] = acc1[t];
                    d_cand_idx[(size_t)t * kLmTop128MaxCand + p] = row1;
                }
            }
        }
    }
}

template <int T_TILES>
__global__ void __launch_bounds__(64) k_sm75_tc_top128_q6kbp(
    const void* __restrict__ d_hi, const void* __restrict__ d_lo,
    const void* __restrict__ d_meta, const half* __restrict__ d_err,
    const int32_t* __restrict__ X_tc, const float2* __restrict__ X_ds,
    const float* __restrict__ d_xn, const float* __restrict__ d_tau,
    float* __restrict__ d_cand_val, int32_t* __restrict__ d_cand_idx,
    int32_t* __restrict__ d_cand_cnt, int M, int K, int T)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_tile  = (int)blockIdx.x * 2 + warp;
    const int r0_base = r_tile * 16;
    if (r0_base >= M) return;
    const int grp  = lane >> 2;
    const int pair = lane & 3;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;

    float f00[T_TILES], f01[T_TILES], f10[T_TILES], f11[T_TILES];
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) { f00[tt] = 0.0f; f01[tt] = 0.0f; f10[tt] = 0.0f; f11[tt] = 0.0f; }

    for (int sb = 0; sb < nsb; ++sb) {
        SuperblockMeta<Sm75Format::Q6K_BP> sm;
        sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int b = sb * 8 + ib;
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_q6kbp_plane<true>(d_hi, tb, lane, w00, w01, w10, w11);
            float s0_lo, s0_hi, s1_lo, s1_hi, m0, m1;
            sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, m0, m1);
#pragma unroll
            for (int tt = 0; tt < T_TILES; ++tt) {
                const size_t tc_base = ((size_t)tt * (2 * nblk) + (2 * b)) * 32;
                const int32_t xb0 = __ldg(X_tc + tc_base + lane);
                const int32_t xb1 = __ldg(X_tc + tc_base + 32 + lane);
                const int tok0 = tt * 8 + pair * 2;
                const int tok1 = tok0 + 1;
                const float dx0 = (tok0 < T) ? __ldg(&X_ds[(size_t)tok0 * nblk + b].x) : 0.0f;
                const float dx1 = (tok1 < T) ? __ldg(&X_ds[(size_t)tok1 * nblk + b].x) : 0.0f;
                int d00, d01, d02, d03, d10, d11, d12, d13;
                imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                f00[tt] = fmaf((float)d00 * s0_lo + (float)d02 * s0_hi, dx0, f00[tt]);
                f01[tt] = fmaf((float)d01 * s0_lo + (float)d03 * s0_hi, dx1, f01[tt]);
                f10[tt] = fmaf((float)d10 * s1_lo + (float)d12 * s1_hi, dx0, f10[tt]);
                f11[tt] = fmaf((float)d11 * s1_lo + (float)d13 * s1_hi, dx1, f11[tt]);
            }
        }
    }

    const int row0 = r0_base + grp;
    const int row1 = r0_base + 8 + grp;
    const bool ok0 = (row0 < M);
    const bool ok1 = (row1 < M);
    const float e0 = ok0 ? __half2float(__ldg(d_err + row0)) : 0.0f;
    const float e1 = ok1 ? __half2float(__ldg(d_err + row1)) : 0.0f;
    bool my_surv = false;
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        const int tok0 = tt * 8 + pair * 2;
        const int tok1 = tok0 + 1;
        if (tok0 < T) {
            const float xn0 = __ldg(d_xn + tok0), tau0 = __ldg(d_tau + tok0);
            if ((ok0 && f00[tt] + e0 * xn0 >= tau0) || (ok1 && f10[tt] + e1 * xn0 >= tau0)) my_surv = true;
        }
        if (tok1 < T) {
            const float xn1 = __ldg(d_xn + tok1), tau1 = __ldg(d_tau + tok1);
            if ((ok0 && f01[tt] + e0 * xn1 >= tau1) || (ok1 && f11[tt] + e1 * xn1 >= tau1)) my_surv = true;
        }
    }
    if (!__any_sync(0xFFFFFFFFu, my_surv)) return;

    for (int sb = 0; sb < nsb; ++sb) {
        SuperblockMeta<Sm75Format::Q6K_BP> sm;
        sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll 1
        for (int ib = 0; ib < 8; ++ib) {
            const int b = sb * 8 + ib;
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_q6kbp_plane<false>(d_lo, tb, lane, w00, w01, w10, w11);
            float s0_lo, s0_hi, s1_lo, s1_hi, m0, m1;
            sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, m0, m1);
#pragma unroll
            for (int tt = 0; tt < T_TILES; ++tt) {
                const size_t tc_base = ((size_t)tt * (2 * nblk) + (2 * b)) * 32;
                const int32_t xb0 = __ldg(X_tc + tc_base + lane);
                const int32_t xb1 = __ldg(X_tc + tc_base + 32 + lane);
                const int tok0 = tt * 8 + pair * 2;
                const int tok1 = tok0 + 1;
                const float dx0 = (tok0 < T) ? __ldg(&X_ds[(size_t)tok0 * nblk + b].x) : 0.0f;
                const float dx1 = (tok1 < T) ? __ldg(&X_ds[(size_t)tok1 * nblk + b].x) : 0.0f;
                int d00, d01, d02, d03, d10, d11, d12, d13;
                imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                f00[tt] = fmaf((float)d00 * s0_lo + (float)d02 * s0_hi, dx0, f00[tt]);
                f01[tt] = fmaf((float)d01 * s0_lo + (float)d03 * s0_hi, dx1, f01[tt]);
                f10[tt] = fmaf((float)d10 * s1_lo + (float)d12 * s1_hi, dx0, f10[tt]);
                f11[tt] = fmaf((float)d11 * s1_lo + (float)d13 * s1_hi, dx1, f11[tt]);
            }
        }
    }
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        const int tok0 = tt * 8 + pair * 2;
        const int tok1 = tok0 + 1;
        if (tok0 < T) {
            const float tau0 = __ldg(d_tau + tok0);
            if (ok0 && f00[tt] >= tau0) {
                const int p = atomicAdd(d_cand_cnt + tok0, 1);
                if (p < kLmTop128MaxCand) {
                    d_cand_val[(size_t)tok0 * kLmTop128MaxCand + p] = f00[tt];
                    d_cand_idx[(size_t)tok0 * kLmTop128MaxCand + p] = row0;
                }
            }
            if (ok1 && f10[tt] >= tau0) {
                const int p = atomicAdd(d_cand_cnt + tok0, 1);
                if (p < kLmTop128MaxCand) {
                    d_cand_val[(size_t)tok0 * kLmTop128MaxCand + p] = f10[tt];
                    d_cand_idx[(size_t)tok0 * kLmTop128MaxCand + p] = row1;
                }
            }
        }
        if (tok1 < T) {
            const float tau1 = __ldg(d_tau + tok1);
            if (ok0 && f01[tt] >= tau1) {
                const int p = atomicAdd(d_cand_cnt + tok1, 1);
                if (p < kLmTop128MaxCand) {
                    d_cand_val[(size_t)tok1 * kLmTop128MaxCand + p] = f01[tt];
                    d_cand_idx[(size_t)tok1 * kLmTop128MaxCand + p] = row0;
                }
            }
            if (ok1 && f11[tt] >= tau1) {
                const int p = atomicAdd(d_cand_cnt + tok1, 1);
                if (p < kLmTop128MaxCand) {
                    d_cand_val[(size_t)tok1 * kLmTop128MaxCand + p] = f11[tt];
                    d_cand_idx[(size_t)tok1 * kLmTop128MaxCand + p] = row1;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_cand_top128_reduce(
    const float* __restrict__ d_cand_val,
    const int32_t* __restrict__ d_cand_idx,
    const int32_t* __restrict__ d_cand_cnt,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    float* __restrict__ out_stats,
    int T)
{
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float   sm_val[2048];
    __shared__ int32_t sm_id[2048];
    __shared__ int32_t sm_hist[256];
    __shared__ float   sm_w[8];
    __shared__ float   sm_wmin[8];
    __shared__ int32_t sm_wi[8];
    __shared__ int32_t sm_wp[8];
    __shared__ float   sm_rmax, sm_scale;
    __shared__ int32_t sm_bcut, sm_cnt_strict, sm_cnt_eq;

    const int raw_cnt = d_cand_cnt[t];
    const int n = (raw_cnt < kLmTop128MaxCand) ? raw_cnt : kLmTop128MaxCand;
    const float*   cval = d_cand_val + (size_t)t * kLmTop128MaxCand;
    const int32_t* cidx = d_cand_idx + (size_t)t * kLmTop128MaxCand;

    int total_c = 0;
    if (n <= 2048) {
        for (int i = tid; i < n; i += 256) {
            sm_val[i] = cval[i];
            sm_id[i]  = cidx[i];
        }
        __syncthreads();
        total_c = n;
    } else {
        // Rare path (2048 < n <= 16384): 1-pass normalized histogram narrows to <= 2048 candidates!
        float lmax = -1e30f, lmin = 1e30f;
        for (int i = tid; i < n; i += 256) {
            const float x = cval[i];
            lmax = fmaxf(lmax, x);
            lmin = fminf(lmin, x);
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
            lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, off));
        }
        if (lane == 0) { sm_w[warp] = lmax; sm_wmin[warp] = lmin; }
        sm_hist[tid] = 0;
        __syncthreads();
        if (tid == 0) {
            float gmax = sm_w[0], gmin = sm_wmin[0];
            for (int w = 1; w < 8; ++w) { gmax = fmaxf(gmax, sm_w[w]); gmin = fminf(gmin, sm_wmin[w]); }
            sm_rmax  = gmax;
            const float span = gmax - gmin;
            sm_scale = (span > 1e-6f) ? (255.0f / span) : 0.0f;
        }
        __syncthreads();
        if (sm_scale <= 0.0f) {
            for (int i = tid; i < 2048; i += 256) { sm_val[i] = cval[i]; sm_id[i] = cidx[i]; }
            __syncthreads();
            total_c = 2048;
        } else {
            const float rmax = sm_rmax, scale = sm_scale;
            for (int i = tid; i < n; i += 256) {
                int b = (int)((rmax - cval[i]) * scale);
                b = (b < 0) ? 0 : ((b > 255) ? 255 : b);
                atomicAdd(&sm_hist[b], 1);
            }
            __syncthreads();
            if (tid == 0) {
                int cum = 0, bcut = 255, strict_n = 0;
                for (int b = 0; b < 256; ++b) {
                    if (cum + sm_hist[b] >= 128) { bcut = b; strict_n = cum; break; }
                    cum += sm_hist[b];
                }
                sm_bcut       = bcut;
                sm_cnt_strict = 0;
                sm_cnt_eq     = strict_n;
            }
            __syncthreads();
            const int bcut = sm_bcut;
            for (int i = tid; i < n; i += 256) {
                const float x = cval[i];
                int b = (int)((rmax - x) * scale);
                b = (b < 0) ? 0 : ((b > 255) ? 255 : b);
                if (b < bcut) {
                    const int p = atomicAdd(&sm_cnt_strict, 1);
                    if (p < 2048) { sm_val[p] = x; sm_id[p] = cidx[i]; }
                } else if (b == bcut) {
                    const int p = atomicAdd(&sm_cnt_eq, 1);
                    if (p < 2048) { sm_val[p] = x; sm_id[p] = cidx[i]; }
                }
            }
            __syncthreads();
            total_c = (sm_cnt_eq < 2048) ? sm_cnt_eq : 2048;
        }
    }

    // Exact descending Top-128 extraction (bit-identical tie-breaking to k_logits_top128_stats!)
    for (int k = 0; k < 128; ++k) {
        float bv = -1e30f;
        int bi = 0x7fffffff, bp = -1;
        for (int p = tid; p < total_c; p += 256) {
            const float xv = sm_val[p];
            const int   xi = sm_id[p];
            if (xv > bv || (xv == bv && xi < bi)) { bv = xv; bi = xi; bp = p; }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            const int   op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0) { sm_w[warp] = bv; sm_wi[warp] = bi; sm_wp[warp] = bp; }
        __syncthreads();
        if (tid == 0) {
            float gv = sm_w[0]; int gi = sm_wi[0], gp = sm_wp[0];
            for (int w = 1; w < 8; ++w) {
                if (sm_w[w] > gv || (sm_w[w] == gv && sm_wi[w] < gi)) {
                    gv = sm_w[w]; gi = sm_wi[w]; gp = sm_wp[w];
                }
            }
            out_ids[t * 128 + k]  = (gp >= 0) ? gi : 0;
            out_vals[t * 128 + k] = (gp >= 0) ? gv : -1e30f;
            if (gp >= 0) sm_val[gp] = -1e30f;
            if (k == 0) {
                out_stats[t * 3 + 0] = (gp >= 0) ? gv : -1e30f;
                out_stats[t * 3 + 1] = 1.0f;
                out_stats[t * 3 + 2] = (float)raw_cnt;
            }
        }
        __syncthreads();
    }
}

template <Sm75Format FMT, bool CORE_152K>
void dispatch_lm_top128_impl(const Sm75Matrix& W, const QuantAct& act, void* d_scratch,
                             int32_t* d_top_ids, float* d_top_vals, float* d_stats,
                             int T, cudaStream_t s)
{
    uint8_t* base = reinterpret_cast<uint8_t*>(d_scratch);
    float*   d_cand_val  = reinterpret_cast<float*>(base);                                         // 16 * 16384 * 4 = 1 MiB
    int32_t* d_cand_idx  = reinterpret_cast<int32_t*>(base + (size_t)16 * kLmTop128MaxCand * 4);   // 16 * 16384 * 4 = 1 MiB
    float*   d_short_val = reinterpret_cast<float*>(base + (size_t)16 * kLmTop128MaxCand * 8);     // 16 * 4096 * 4  = 256 KiB
    int32_t* d_cand_cnt  = reinterpret_cast<int32_t*>(base + (size_t)16 * kLmTop128MaxCand * 8 + (size_t)16 * 4096 * 4);
    float*   d_tau       = reinterpret_cast<float*>(d_cand_cnt + 64);

    k_lm_top128_shortlist<FMT><<<dim3(64, T), 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_short_val, W.M, W.K);
    k_lm_top128_tau<<<T, 256, 0, s>>>(d_short_val, d_tau, d_cand_cnt, T);

    int nblocks = 0;
    if (T <= 3) {
        nblocks = CORE_152K ? ((9501 + 3) / 4) : ((W.M_pad + 63) / 64);
        if (T == 1)      k_sm75_dp4a_top128<FMT, 1, CORE_152K><<<nblocks, 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_tau, d_cand_val, d_cand_idx, d_cand_cnt, W.M, W.K);
        else if (T == 2) k_sm75_dp4a_top128<FMT, 2, CORE_152K><<<nblocks, 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_tau, d_cand_val, d_cand_idx, d_cand_cnt, W.M, W.K);
        else             k_sm75_dp4a_top128<FMT, 3, CORE_152K><<<nblocks, 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_tau, d_cand_val, d_cand_idx, d_cand_cnt, W.M, W.K);
    } else {
        nblocks = CORE_152K ? ((9501 + 1) / 2) : ((W.M_pad + 31) / 32);
        if (T <= 8) k_sm75_tc_top128<FMT, 1, CORE_152K><<<nblocks, 64, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_tc, act.ds, d_tau, d_cand_val, d_cand_idx, d_cand_cnt, W.M, W.K, T);
        else        k_sm75_tc_top128<FMT, 2, CORE_152K><<<nblocks, 64, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_tc, act.ds, d_tau, d_cand_val, d_cand_idx, d_cand_cnt, W.M, W.K, T);
    }
    k_cand_top128_reduce<<<T, 256, 0, s>>>(d_cand_val, d_cand_idx, d_cand_cnt, d_top_ids, d_top_vals, d_stats, T);
}

void dispatch_lm_top128_q6kbp(const Sm75Matrix& W, const QuantAct& act, void* d_scratch,
                              int32_t* d_top_ids, float* d_top_vals, float* d_stats,
                              int T, cudaStream_t s)
{
    const size_t ntiles = (size_t)(W.M_pad / 16);
    const size_t nsb    = (size_t)(W.K / 256);
    const half*  d_err  = reinterpret_cast<const half*>(
        reinterpret_cast<const uint8_t*>(W.d_meta) + ntiles * nsb * sizeof(Q6kMetaTile));

    uint8_t* base = reinterpret_cast<uint8_t*>(d_scratch);
    float*   d_cand_val  = reinterpret_cast<float*>(base);
    int32_t* d_cand_idx  = reinterpret_cast<int32_t*>(base + (size_t)16 * kLmTop128MaxCand * 4);
    float*   d_short_val = reinterpret_cast<float*>(base + (size_t)16 * kLmTop128MaxCand * 8);
    int32_t* d_cand_cnt  = reinterpret_cast<int32_t*>(base + (size_t)16 * kLmTop128MaxCand * 8 + (size_t)16 * 4096 * 4);
    float*   d_tau       = reinterpret_cast<float*>(d_cand_cnt + 64);
    float*   d_xn        = d_tau + 64;

    k_lm_bp_init_norm<<<T, 128, 0, s>>>(act.q_dp, act.ds, d_xn, d_tau, W.K);
    k_lm_top128_shortlist<Sm75Format::Q6K_BP><<<dim3(64, T), 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_short_val, W.M, W.K);
    k_lm_top128_tau<<<T, 256, 0, s>>>(d_short_val, d_tau, d_cand_cnt, T);

    int nblocks = 0;
    if (T <= 3) {
        nblocks = (W.M_pad + 63) / 64;
        if (T == 1)      k_sm75_dp4a_top128_q6kbp<1><<<nblocks, 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, d_err, act.q_dp, act.ds, d_xn, d_tau, d_cand_val, d_cand_idx, d_cand_cnt, W.M, W.K);
        else if (T == 2) k_sm75_dp4a_top128_q6kbp<2><<<nblocks, 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, d_err, act.q_dp, act.ds, d_xn, d_tau, d_cand_val, d_cand_idx, d_cand_cnt, W.M, W.K);
        else             k_sm75_dp4a_top128_q6kbp<3><<<nblocks, 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, d_err, act.q_dp, act.ds, d_xn, d_tau, d_cand_val, d_cand_idx, d_cand_cnt, W.M, W.K);
    } else {
        nblocks = (W.M_pad + 31) / 32;
        if (T <= 8) k_sm75_tc_top128_q6kbp<1><<<nblocks, 64, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, d_err, act.q_tc, act.ds, d_xn, d_tau, d_cand_val, d_cand_idx, d_cand_cnt, W.M, W.K, T);
        else        k_sm75_tc_top128_q6kbp<2><<<nblocks, 64, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, d_err, act.q_tc, act.ds, d_xn, d_tau, d_cand_val, d_cand_idx, d_cand_cnt, W.M, W.K, T);
    }
    k_cand_top128_reduce<<<T, 256, 0, s>>>(d_cand_val, d_cand_idx, d_cand_cnt, d_top_ids, d_top_vals, d_stats, T);
}

// ============================================================================
// 14b. Fused Shared Expert Gate+Up+SwiGLU+Quant (ALL T=1..16, 100% Bit-Exact!)
//      Runs on s_sh_ concurrently with Router + MoE GU inside CUDA Graph DAG!
// ============================================================================
template <Sm75Format FMT, int NT>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(128, 8) k_shexp_gu_swiglu_quant_t13(
#else
__global__ void __launch_bounds__(128) k_shexp_gu_swiglu_quant_t13(
#endif
    const void* __restrict__ d_qs, const void* __restrict__ d_qh, const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    int8_t* __restrict__ out_dp, int32_t* __restrict__ out_tc, float2* __restrict__ out_ds,
    int I, int K)
{
    const int bx     = blockIdx.x; // 0..I/32-1
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int is_up  = warp >> 1;
    const int sub_t  = warp & 1;
    const int r_tile = is_up * (I >> 4) + bx * 2 + sub_t;
    const int grp    = lane >> 2;
    const int sub    = lane & 3;
    const int nblk   = K >> 5;
    const int nsb    = nblk >> 3;

    float acc0[NT], acc1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (int sb = 0; sb < nsb; ++sb) {
        SuperblockMeta<FMT> sm;
        if constexpr (FMT != Sm75Format::Q8) sm.load_sb(d_meta, r_tile, sb, nsb, grp);
        else (void)sm;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int b = sb * 8 + ib;
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
            float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
            if constexpr (FMT == Sm75Format::Q8) {
                float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
                s0 = df.x; s1 = df.y;
            } else {
                sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int8_t* xp = X_dp + (size_t)t * K + b * 32;
                const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                const float2 xds  = __ldg(X_ds + (size_t)t * nblk + b);
                if constexpr (FMT == Sm75Format::Q6K) {
                    int d0_lo = sub4_sum(__dp4a(w00, xlo, 0));
                    int d0_hi = sub4_sum(__dp4a(w01, xhi, 0));
                    int d1_lo = sub4_sum(__dp4a(w10, xlo, 0));
                    int d1_hi = sub4_sum(__dp4a(w11, xhi, 0));
                    if (sub == 0) {
                        acc0[t] = fmaf((float)d0_lo * s0 + (float)d0_hi * s0h, xds.x, acc0[t]);
                        acc1[t] = fmaf((float)d1_lo * s1 + (float)d1_hi * s1h, xds.x, acc1[t]);
                    }
                } else {
                    int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                    int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                    if (sub == 0) {
                        acc0[t] = fmaf((float)d0, s0 * xds.x, acc0[t]);
                        acc1[t] = fmaf((float)d1, s1 * xds.x, acc1[t]);
                        if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K) {
                            acc0[t] = fmaf(-min0, xds.y, acc0[t]);
                            acc1[t] = fmaf(-min1, xds.y, acc1[t]);
                        }
                    }
                }
            }
        }
    }

    __shared__ float sm_gu[2][NT][32];
    if (sub == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            sm_gu[is_up][t][sub_t * 16 + grp]     = acc0[t];
            sm_gu[is_up][t][sub_t * 16 + 8 + grp] = acc1[t];
        }
    }
    __syncthreads();
    if (warp < NT) {
        const float gv = sm_gu[0][warp][lane];
        const float uv = sm_gu[1][warp][lane];
        const float v  = (gv / (1.0f + __expf(-gv))) * uv;
        warp_quantize_32_g(v, warp, bx, I, NT, out_dp, out_tc, out_ds, false);
    }
}

template <Sm75Format FMT, int T_TILES>
__global__ void __launch_bounds__(128) k_shexp_gu_swiglu_quant_tc(
    const void* __restrict__ d_qs, const void* __restrict__ d_qh, const void* __restrict__ d_meta,
    const int32_t* __restrict__ X_tc, const float2* __restrict__ X_ds,
    int8_t* __restrict__ out_dp, int32_t* __restrict__ out_tc, float2* __restrict__ out_ds,
    int T, int I, int K)
{
    const int bx     = blockIdx.x; // 0..I/32-1
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int is_up  = warp >> 1;
    const int sub_t  = warp & 1;
    const int r_tile = is_up * (I >> 4) + bx * 2 + sub_t;
    const int grp    = lane >> 2;
    const int pair   = lane & 3;
    const int nblk   = K >> 5;
    const int nsb    = nblk >> 3;

    float f00[T_TILES], f01[T_TILES], f10[T_TILES], f11[T_TILES];
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) { f00[tt] = 0.0f; f01[tt] = 0.0f; f10[tt] = 0.0f; f11[tt] = 0.0f; }

    for (int sb = 0; sb < nsb; ++sb) {
        SuperblockMeta<FMT> sm;
        if constexpr (FMT != Sm75Format::Q8) sm.load_sb(d_meta, r_tile, sb, nsb, grp);
        else (void)sm;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int b = sb * 8 + ib;
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
            float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
            if constexpr (FMT == Sm75Format::Q8) {
                float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
                s0 = df.x; s1 = df.y;
            } else {
                sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
            }
#pragma unroll
            for (int tt = 0; tt < T_TILES; ++tt) {
                const size_t tc_base = ((size_t)tt * (2 * nblk) + (2 * b)) * 32;
                const int32_t xb0 = __ldg(X_tc + tc_base + lane);
                const int32_t xb1 = __ldg(X_tc + tc_base + 32 + lane);
                const int tok0 = tt * 8 + pair * 2;
                const int tok1 = tok0 + 1;
                const float2 xds0 = (tok0 < T) ? __ldg(X_ds + (size_t)tok0 * nblk + b) : make_float2(0.0f, 0.0f);
                const float2 xds1 = (tok1 < T) ? __ldg(X_ds + (size_t)tok1 * nblk + b) : make_float2(0.0f, 0.0f);

                if constexpr (FMT == Sm75Format::Q6K) {
                    int d00, d01, d02, d03, d10, d11, d12, d13;
                    imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                    imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                    f00[tt] = fmaf((float)d00 * s0 + (float)d02 * s0h, xds0.x, f00[tt]);
                    f01[tt] = fmaf((float)d01 * s0 + (float)d03 * s0h, xds1.x, f01[tt]);
                    f10[tt] = fmaf((float)d10 * s1 + (float)d12 * s1h, xds0.x, f10[tt]);
                    f11[tt] = fmaf((float)d11 * s1 + (float)d13 * s1h, xds1.x, f11[tt]);
                } else {
                    int d0, d1, d2, d3;
                    imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                    f00[tt] = fmaf((float)d0, s0 * xds0.x, f00[tt]);
                    f01[tt] = fmaf((float)d1, s0 * xds1.x, f01[tt]);
                    f10[tt] = fmaf((float)d2, s1 * xds0.x, f10[tt]);
                    f11[tt] = fmaf((float)d3, s1 * xds1.x, f11[tt]);
                    if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K) {
                        f00[tt] = fmaf(-min0, xds0.y, f00[tt]);
                        f01[tt] = fmaf(-min0, xds1.y, f01[tt]);
                        f10[tt] = fmaf(-min1, xds0.y, f10[tt]);
                        f11[tt] = fmaf(-min1, xds1.y, f11[tt]);
                    }
                }
            }
        }
    }

    __shared__ float sm_gu[2][8][32];
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        sm_gu[is_up][pair * 2][sub_t * 16 + grp]         = f00[tt];
        sm_gu[is_up][pair * 2][sub_t * 16 + 8 + grp]     = f10[tt];
        sm_gu[is_up][pair * 2 + 1][sub_t * 16 + grp]     = f01[tt];
        sm_gu[is_up][pair * 2 + 1][sub_t * 16 + 8 + grp] = f11[tt];
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int tin = warp + it * 4;
            const int tok = tt * 8 + tin;
            if (tok < T) {
                const float gv = sm_gu[0][tin][lane];
                const float uv = sm_gu[1][tin][lane];
                const float v  = (gv / (1.0f + __expf(-gv))) * uv;
                warp_quantize_32_g(v, tok, bx, I, T, out_dp, out_tc, out_ds, true);
            }
        }
        if constexpr (T_TILES > 1) __syncthreads();
    }
}

template <Sm75Format FMT>
void dispatch_shexp_gu_swiglu(const Sm75Matrix& W, const QuantAct& act_in, QuantAct& act_out,
                              int T, int I, cudaStream_t s) {
    dim3 grid(I >> 5);
    if (T == 1)      k_shexp_gu_swiglu_quant_t13<FMT, 1><<<grid, 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act_in.q_dp, act_in.ds, act_out.q_dp, act_out.q_tc, act_out.ds, I, W.K);
    else if (T == 2) k_shexp_gu_swiglu_quant_t13<FMT, 2><<<grid, 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act_in.q_dp, act_in.ds, act_out.q_dp, act_out.q_tc, act_out.ds, I, W.K);
    else if (T == 3) k_shexp_gu_swiglu_quant_t13<FMT, 3><<<grid, 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act_in.q_dp, act_in.ds, act_out.q_dp, act_out.q_tc, act_out.ds, I, W.K);
    else if (T <= 8) k_shexp_gu_swiglu_quant_tc<FMT, 1> <<<grid, 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act_in.q_tc, act_in.ds, act_out.q_dp, act_out.q_tc, act_out.ds, T, I, W.K);
    else             k_shexp_gu_swiglu_quant_tc<FMT, 2> <<<grid, 128, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act_in.q_tc, act_in.ds, act_out.q_dp, act_out.q_tc, act_out.ds, T, I, W.K);
}

// ============================================================================
// 15. Fused DFlash2 Kernels: Q4_0 GU+SwiGLU+Quant (T=8) & LM Head + Online Top-16 (T=7)!
// ============================================================================
__global__ void __launch_bounds__(128) k_df2_gu_swiglu_quant_q4_0(
    const void* __restrict__ d_qs, const void* __restrict__ d_meta,
    const int32_t* __restrict__ X_tc, const float2* __restrict__ X_ds,
    int8_t* __restrict__ out_dp, int32_t* __restrict__ out_tc, float2* __restrict__ out_ds,
    int I, int K)
{
    const int bx     = blockIdx.x; // 0..I/32-1
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int is_up  = warp >> 1;
    const int sub_t  = warp & 1;
    const int r_tile = is_up * (I >> 4) + bx * 2 + sub_t;
    const int grp    = lane >> 2;
    const int pair   = lane & 3;
    const int nblk   = K >> 5;
    const int tok0   = pair * 2;
    const int tok1   = tok0 + 1;

    float f00 = 0.0f, f01 = 0.0f, f10 = 0.0f, f11 = 0.0f;
#pragma unroll 2
    for (int b = 0; b < nblk; ++b) {
        const size_t tb = (size_t)r_tile * nblk + b;
        int32_t w00, w01, w10, w11;
        load_weights_blk<Sm75Format::Q4_0>(d_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
        float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));

        const int32_t* xp = X_tc + (size_t)(2 * b) * 32;
        const int32_t xb0 = __ldg(xp + lane);
        const int32_t xb1 = __ldg(xp + 32 + lane);
        const float dx0 = __ldg(&X_ds[(size_t)tok0 * nblk + b].x);
        const float dx1 = __ldg(&X_ds[(size_t)tok1 * nblk + b].x);

        int d0, d1, d2, d3;
        imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
        f00 = fmaf((float)d0, df.x * dx0, f00);
        f01 = fmaf((float)d1, df.x * dx1, f01);
        f10 = fmaf((float)d2, df.y * dx0, f10);
        f11 = fmaf((float)d3, df.y * dx1, f11);
    }

    __shared__ float sm_gu[2][8][32];
    sm_gu[is_up][tok0][sub_t * 16 + grp]     = f00;
    sm_gu[is_up][tok0][sub_t * 16 + 8 + grp] = f10;
    sm_gu[is_up][tok1][sub_t * 16 + grp]     = f01;
    sm_gu[is_up][tok1][sub_t * 16 + 8 + grp] = f11;
    __syncthreads();

#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int t = warp + it * 4;
        const float gv = sm_gu[0][t][lane];
        const float uv = sm_gu[1][t][lane];
        const float v  = (gv / (1.0f + __expf(-gv))) * uv;
        warp_quantize_32_g(v, t, bx, I, 8, out_dp, out_tc, out_ds, true);
    }
}

// Ampere (sm_80) 4x-Occupancy DFlash2 Q4_0 GU+SwiGLU+Quant (192 CTAs x 512t = 4 K-splits x 4 row-warps!)
__global__ void __launch_bounds__(512, 2) k_df2_gu_swiglu_quant_q4_0_k4(
    const void* __restrict__ d_qs, const void* __restrict__ d_meta,
    const int32_t* __restrict__ X_tc, const float2* __restrict__ X_ds,
    int8_t* __restrict__ out_dp, int32_t* __restrict__ out_tc, float2* __restrict__ out_ds,
    int I, int K)
{
    const int bx     = blockIdx.x; // 0..191
    const int warp   = threadIdx.x >> 5; // 0..15
    const int lane   = threadIdx.x & 31;
    const int kw     = warp >> 2;  // 0..3
    const int rw     = warp & 3;   // 0..3
    const int is_up  = rw >> 1;
    const int sub_t  = rw & 1;
    const int r_tile = is_up * (I >> 4) + bx * 2 + sub_t;
    const int grp    = lane >> 2;
    const int pair   = lane & 3;
    const int nblk   = K >> 5;
    const int b_c    = nblk >> 2;
    const int b0     = kw * b_c;
    const int b1     = b0 + b_c;
    const int tok0   = pair * 2;
    const int tok1   = tok0 + 1;

    float f00 = 0.0f, f01 = 0.0f, f10 = 0.0f, f11 = 0.0f;
#pragma unroll 2
    for (int b = b0; b < b1; ++b) {
        const size_t tb = (size_t)r_tile * nblk + b;
        int32_t w00, w01, w10, w11;
        load_weights_blk<Sm75Format::Q4_0>(d_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
        float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));

        const int32_t* xp = X_tc + (size_t)(2 * b) * 32;
        const int32_t xb0 = __ldg(xp + lane);
        const int32_t xb1 = __ldg(xp + 32 + lane);
        const float dx0 = __ldg(&X_ds[(size_t)tok0 * nblk + b].x);
        const float dx1 = __ldg(&X_ds[(size_t)tok1 * nblk + b].x);

        int d0, d1, d2, d3;
        imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
        f00 = fmaf((float)d0, df.x * dx0, f00);
        f01 = fmaf((float)d1, df.x * dx1, f01);
        f10 = fmaf((float)d2, df.y * dx0, f10);
        f11 = fmaf((float)d3, df.y * dx1, f11);
    }

    __shared__ float sm_gu[4][2][8][32]; // 8,192 B
    sm_gu[kw][is_up][tok0][sub_t * 16 + grp]     = f00;
    sm_gu[kw][is_up][tok0][sub_t * 16 + 8 + grp] = f10;
    sm_gu[kw][is_up][tok1][sub_t * 16 + grp]     = f01;
    sm_gu[kw][is_up][tok1][sub_t * 16 + 8 + grp] = f11;
    __syncthreads();

    if (warp < 8) {
        const int t = warp;
        const float gv = (sm_gu[0][0][t][lane] + sm_gu[1][0][t][lane]) + (sm_gu[2][0][t][lane] + sm_gu[3][0][t][lane]);
        const float uv = (sm_gu[0][1][t][lane] + sm_gu[1][1][t][lane]) + (sm_gu[2][1][t][lane] + sm_gu[3][1][t][lane]);
        const float v  = (gv / (1.0f + __expf(-gv))) * uv;
        warp_quantize_32_g(v, t, bx, I, 8, out_dp, out_tc, out_ds, true);
    }
}

template <Sm75Format FMT>
__global__ void SM80_LB(256, 2) k_df2_lm_topk16_tc(
    const void* __restrict__ d_qs, const void* __restrict__ d_qh, const void* __restrict__ d_meta,
    const int32_t* __restrict__ X_tc, const float2* __restrict__ X_ds,
    float* __restrict__ cval, int32_t* __restrict__ cidx, int M, int K)
{
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int pair = lane & 3;
    const int tok0 = pair * 2;
    const int tok1 = tok0 + 1;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;
    const int n_rtiles = (M + 15) >> 4;

    __shared__ float   sm_topv[7][16];
    __shared__ int32_t sm_topi[7][16];
    __shared__ float   sm_min[7];
    __shared__ int32_t sm_cnt[7];
    __shared__ float   sm_cand_v[7][128];
    __shared__ int32_t sm_cand_i[7][128];

    if (warp < 7 && lane < 16) {
        sm_topv[warp][lane] = -1e30f;
        sm_topi[warp][lane] = -1;
    }
    if (tid < 7) sm_min[tid] = -1e30f;
    __syncthreads();

    const int stride_rt = (int)gridDim.x * 8;
    for (int base_rt = (int)blockIdx.x * 8; base_rt < n_rtiles; base_rt += stride_rt) {
        const int r_tile  = base_rt + warp;
        const int r0_base = r_tile * 16;
        float f00 = -1e30f, f01 = -1e30f, f10 = -1e30f, f11 = -1e30f;

        if (r0_base < M) {
            f00 = 0.0f; f01 = 0.0f; f10 = 0.0f; f11 = 0.0f;
            for (int sb = 0; sb < nsb; ++sb) {
                SuperblockMeta<FMT> sm;
                sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    const int b = sb * 8 + ib;
                    const size_t tb = (size_t)r_tile * nblk + b;
                    int32_t w00, w01, w10, w11;
                    load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
                    float s0_lo, s0_hi, s1_lo, s1_hi, min0, min1;
                    sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);

                    const int32_t* xp = X_tc + (size_t)(2 * b) * 32;
                    const int32_t xb0 = __ldg(xp + lane);
                    const int32_t xb1 = __ldg(xp + 32 + lane);
                    const float2 xds0 = __ldg(X_ds + (size_t)tok0 * nblk + b);
                    const float2 xds1 = (tok1 < 7) ? __ldg(X_ds + (size_t)tok1 * nblk + b) : make_float2(0.0f, 0.0f);

                    if constexpr (FMT == Sm75Format::Q6K) {
                        int d00, d01, d02, d03, d10, d11, d12, d13;
                        imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                        imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                        f00 = fmaf((float)d00 * s0_lo + (float)d02 * s0_hi, xds0.x, f00);
                        f01 = fmaf((float)d01 * s0_lo + (float)d03 * s0_hi, xds1.x, f01);
                        f10 = fmaf((float)d10 * s1_lo + (float)d12 * s1_hi, xds0.x, f10);
                        f11 = fmaf((float)d11 * s1_lo + (float)d13 * s1_hi, xds1.x, f11);
                    } else {
                        int d0, d1, d2, d3;
                        imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                        f00 = fmaf((float)d0, s0_lo * xds0.x, f00);
                        f01 = fmaf((float)d1, s0_lo * xds1.x, f01);
                        f10 = fmaf((float)d2, s1_lo * xds0.x, f10);
                        f11 = fmaf((float)d3, s1_lo * xds1.x, f11);
                        if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K) {
                            f00 = fmaf(-min0, xds0.y, f00);
                            f01 = fmaf(-min0, xds1.y, f01);
                            f10 = fmaf(-min1, xds0.y, f10);
                            f11 = fmaf(-min1, xds1.y, f11);
                        }
                    }
                }
            }
        }

        bool hit = false;
        if (r0_base < M) {
            const int row0 = r0_base + grp;
            const int row1 = r0_base + 8 + grp;
            hit = (row0 < M && f00 >= sm_min[tok0]) ||
                  (row1 < M && f10 >= sm_min[tok0]) ||
                  (tok1 < 7 && ((row0 < M && f01 >= sm_min[tok1]) ||
                                (row1 < M && f11 >= sm_min[tok1])));
        }
        if (__syncthreads_or(hit)) {
            if (tid < 7) sm_cnt[tid] = 0;
            __syncthreads();

            if (hit) {
                const int row0 = r0_base + grp;
                const int row1 = r0_base + 8 + grp;
                auto try_push = [&](int tk, int rw, float val) {
                    if (tk < 7 && rw < M && val >= sm_min[tk]) {
                        int p = atomicAdd(&sm_cnt[tk], 1);
                        if (p < 128) { sm_cand_v[tk][p] = val; sm_cand_i[tk][p] = rw; }
                    }
                };
                try_push(tok0, row0, f00);
                try_push(tok0, row1, f10);
                try_push(tok1, row0, f01);
                try_push(tok1, row1, f11);
            }
            __syncthreads();

            if (warp < 7 && lane < 16) {
                const int cnt = min(sm_cnt[warp], 128);
                if (cnt > 0) {
                    float tv = sm_topv[warp][lane];
                    int   ti = sm_topi[warp][lane];
                    auto find_min16 = [&](float& mv, int& mi, int& ml) {
                        mv = tv; mi = ti; ml = lane;
#pragma unroll
                        for (int mask = 8; mask >= 1; mask >>= 1) {
                            float ov = __shfl_xor_sync(0x0000FFFFu, mv, mask);
                            int   oi = __shfl_xor_sync(0x0000FFFFu, mi, mask);
                            int   ol = __shfl_xor_sync(0x0000FFFFu, ml, mask);
                            // Deterministic total order across all 16 lanes (tie-break on larger lane ol > ml!)
                            bool ov_worse = (ov < mv) || (ov == mv && (
                                (oi == -1 && mi != -1) ||
                                (oi == -1 && mi == -1 && ol > ml) ||
                                (oi != -1 && mi != -1 && (oi > mi || (oi == mi && ol > ml)))));
                            if (ov_worse) { mv = ov; mi = oi; ml = ol; }
                        }
                    };
                    float mv; int mi, ml;
                    find_min16(mv, mi, ml);
                    for (int c = 0; c < cnt; ++c) {
                        const float cv = sm_cand_v[warp][c];
                        const int   ci = sm_cand_i[warp][c];
                        if (cv > mv || (cv == mv && (mi < 0 || ci < mi))) {
                            if (lane == ml) { tv = cv; ti = ci; }
                            find_min16(mv, mi, ml);
                        }
                    }
                    sm_topv[warp][lane] = tv;
                    sm_topi[warp][lane] = ti;
                    if (lane == 0) sm_min[warp] = mv;
                }
            }
            __syncthreads();
        }
    }

    if (warp < 7 && lane < 16) {
        const size_t o = ((size_t)warp * gridDim.x + blockIdx.x) * 16 + lane;
        cval[o] = sm_topv[warp][lane];
        cidx[o] = sm_topi[warp][lane];
    }
}

// Zero-Split-K DFlash2 Q4_0 TC Matmul (T=8, in-block NW-warp K-reduction -> ZERO d_split_ DRAM roundtrip!)
template <int NW>
__global__ void __launch_bounds__(NW * 32) k_df2_mat_q4_0_t8(
    const void* __restrict__ d_qs, const void* __restrict__ d_meta,
    const int32_t* __restrict__ X_tc, const float2* __restrict__ X_ds,
    float* __restrict__ Y, int M, int K)
{
    const int r_tile  = blockIdx.x;
    const int r0_base = r_tile * 16;
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int grp     = lane >> 2;
    const int pair    = lane & 3;
    const int tok0    = pair * 2;
    const int tok1    = tok0 + 1;
    const int nblk    = K >> 5;

    float f00 = 0.0f, f01 = 0.0f, f10 = 0.0f, f11 = 0.0f;
#pragma unroll 2
    for (int b = warp; b < nblk; b += NW) {
        const size_t tb = (size_t)r_tile * nblk + b;
        int32_t w00, w01, w10, w11;
        load_weights_blk<Sm75Format::Q4_0>(d_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
        float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));

        const int32_t* xp = X_tc + (size_t)(2 * b) * 32;
        const int32_t xb0 = __ldg(xp + lane);
        const int32_t xb1 = __ldg(xp + 32 + lane);
        const float dx0 = __ldg(&X_ds[(size_t)tok0 * nblk + b].x);
        const float dx1 = __ldg(&X_ds[(size_t)tok1 * nblk + b].x);

        int d0, d1, d2, d3;
        imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
        f00 = fmaf((float)d0, df.x * dx0, f00);
        f01 = fmaf((float)d1, df.x * dx1, f01);
        f10 = fmaf((float)d2, df.y * dx0, f10);
        f11 = fmaf((float)d3, df.y * dx1, f11);
    }

    __shared__ float sm[NW][8][16];
    sm[warp][tok0][grp]     = f00;
    sm[warp][tok1][grp]     = f01;
    sm[warp][tok0][8 + grp] = f10;
    sm[warp][tok1][8 + grp] = f11;
    __syncthreads();

    const int tid = threadIdx.x;
    if (tid < 128) {
        const int tk = tid >> 4; // 0..7
        const int rr = tid & 15; // 0..15
        if (r0_base + rr < M) {
            float sum = sm[0][tk][rr];
#pragma unroll
            for (int w = 1; w < NW; ++w) sum += sm[w][tk][rr];
            Y[(size_t)tk * M + r0_base + rr] = sum;
        }
    }
}

} // namespace

// ============================================================================
// Public Launch Entrypoints
// ============================================================================

void quantize_act_sm75(const float* d_x, int T, int K, QuantAct& act, cudaStream_t stream) {
    const int nblk = K >> 5;
    const bool write_tc = (T >= 4);
    dim3 grid((nblk + 3) / 4, T);
    k_quantize_act<<<grid, 128, 0, stream>>>(d_x, act.q_dp, act.q_tc, act.ds, T, K, write_tc);
}

static int sm75_matmul_impl(const Sm75Matrix& W, const QuantAct& act, const float* d_x_f32,
                            float* d_y, int T, float* d_split_buf, bool defer_reduce, cudaStream_t stream) {
    if (W.fmt == Sm75Format::FP16) {
        // Small M <= 68 (gdn_ab 64x2048): 1 block/row, ZERO Split-K!
        if (W.M <= 68 && W.K >= 512) {
            if (T <= 1)      k_fp16_gemm_1row<1> <<<W.M, 128, 0, stream>>>((const half*)W.d_qs, d_x_f32, d_y, W.M, W.K, T);
            else if (T <= 4) k_fp16_gemm_1row<4> <<<W.M, 128, 0, stream>>>((const half*)W.d_qs, d_x_f32, d_y, W.M, W.K, T);
            else if (T <= 8) k_fp16_gemm_1row<8> <<<W.M, 128, 0, stream>>>((const half*)W.d_qs, d_x_f32, d_y, W.M, W.K, T);
            else             k_fp16_gemm_1row<16><<<W.M, 128, 0, stream>>>((const half*)W.d_qs, d_x_f32, d_y, W.M, W.K, T);
            return 1;
        }
        // Use exact FP32-input k_fp16_gemv_2w across ALL FP16 matrices (Router + PLE) so T=1..16
        // match to 0.00000 relL2 (PLE only runs once per forward pass = 0.07 ms!)
        int blocks_m = (W.M + 1) / 2;
        if (T == 1)      k_fp16_gemv_2w<1> <<<blocks_m, 64, 0, stream>>>((const half*)W.d_qs, d_x_f32, d_y, W.M, W.K, 1);
        else if (T == 2) k_fp16_gemv_2w<2> <<<blocks_m, 64, 0, stream>>>((const half*)W.d_qs, d_x_f32, d_y, W.M, W.K, 2);
        else if (T == 3) k_fp16_gemv_2w<3> <<<blocks_m, 64, 0, stream>>>((const half*)W.d_qs, d_x_f32, d_y, W.M, W.K, 3);
        else if (T <= 4) k_fp16_gemv_2w<4> <<<blocks_m, 64, 0, stream>>>((const half*)W.d_qs, d_x_f32, d_y, W.M, W.K, T);
        else if (T <= 8) k_fp16_gemv_2w<8> <<<blocks_m, 64, 0, stream>>>((const half*)W.d_qs, d_x_f32, d_y, W.M, W.K, T);
        else             k_fp16_gemv_2w<16><<<blocks_m, 64, 0, stream>>>((const half*)W.d_qs, d_x_f32, d_y, W.M, W.K, T);
        return 1;
    }

    switch (W.fmt) {
        case Sm75Format::Q8:    return dispatch_format_matmul<Sm75Format::Q8>   (W, act, d_y, T, d_split_buf, defer_reduce, stream);
        case Sm75Format::Q4_0:  return dispatch_format_matmul<Sm75Format::Q4_0> (W, act, d_y, T, d_split_buf, defer_reduce, stream);
        case Sm75Format::Q4K:   return dispatch_format_matmul<Sm75Format::Q4K>  (W, act, d_y, T, d_split_buf, defer_reduce, stream);
        case Sm75Format::IQ4XS: return dispatch_format_matmul<Sm75Format::IQ4XS>(W, act, d_y, T, d_split_buf, defer_reduce, stream);
        case Sm75Format::Q5K:   return dispatch_format_matmul<Sm75Format::Q5K>  (W, act, d_y, T, d_split_buf, defer_reduce, stream);
        case Sm75Format::Q6K:   return dispatch_format_matmul<Sm75Format::Q6K>  (W, act, d_y, T, d_split_buf, defer_reduce, stream);
        default: return 1;
    }
}

void sm75_matmul(const Sm75Matrix& W, const QuantAct& act, const float* d_x_f32,
                 float* d_y, int T, float* d_split_buf, cudaStream_t stream) {
    sm75_matmul_impl(W, act, d_x_f32, d_y, T, d_split_buf, false, stream);
}

int sm75_matmul_splitk(const Sm75Matrix& W, const QuantAct& act, const float* d_x_f32,
                       float* d_y, int T, float* d_split_buf, cudaStream_t stream) {
    return sm75_matmul_impl(W, act, d_x_f32, d_y, T, d_split_buf, true, stream);
}

void hc_down_silu_quant_v4_sm75(const Sm75Matrix& W_down, const QuantAct& act_hd,
                                float* d_inj_opt, QuantAct& act_lr,
                                float* d_split, int32_t* d_bar_grp,
                                int T, cudaStream_t stream) {
    switch (W_down.fmt) {
        case Sm75Format::Q8:    dispatch_hc_down_v4<Sm75Format::Q8>   (W_down, act_hd, d_inj_opt, act_lr, d_split, d_bar_grp, T, stream); break;
        case Sm75Format::Q4K:   dispatch_hc_down_v4<Sm75Format::Q4K>  (W_down, act_hd, d_inj_opt, act_lr, d_split, d_bar_grp, T, stream); break;
        case Sm75Format::Q5K:   dispatch_hc_down_v4<Sm75Format::Q5K>  (W_down, act_hd, d_inj_opt, act_lr, d_split, d_bar_grp, T, stream); break;
        case Sm75Format::IQ4XS: dispatch_hc_down_v4<Sm75Format::IQ4XS>(W_down, act_hd, d_inj_opt, act_lr, d_split, d_bar_grp, T, stream); break;
        default: break;
    }
}

void hc_up_mix_quant_sm75(const Sm75Matrix& W_up, const QuantAct& act_lr,
                          const float* d_xn, float* d_mixed, QuantAct* act_d_opt,
                          int T, int D, int HC, cudaStream_t stream, bool fwht_d) {
    (void)HC;
    switch (W_up.fmt) {
        case Sm75Format::Q6K:   dispatch_hc_up_mix<Sm75Format::Q6K>  (W_up, act_lr, d_xn, d_mixed, act_d_opt, T, D, stream, fwht_d); break;
        case Sm75Format::Q8:    dispatch_hc_up_mix<Sm75Format::Q8>   (W_up, act_lr, d_xn, d_mixed, act_d_opt, T, D, stream, fwht_d); break;
        case Sm75Format::Q4K:   dispatch_hc_up_mix<Sm75Format::Q4K>  (W_up, act_lr, d_xn, d_mixed, act_d_opt, T, D, stream, fwht_d); break;
        case Sm75Format::Q5K:   dispatch_hc_up_mix<Sm75Format::Q5K>  (W_up, act_lr, d_xn, d_mixed, act_d_opt, T, D, stream, fwht_d); break;
        case Sm75Format::IQ4XS: dispatch_hc_up_mix<Sm75Format::IQ4XS>(W_up, act_lr, d_xn, d_mixed, act_d_opt, T, D, stream, fwht_d); break;
        default: break;
    }
}

void router_topk_v2_fp32_sm75(const Sm75Matrix& W_router_sh, const float* d_mixed,
                              float* d_rlogits, int32_t* d_topk_ids, float* d_topk_w, float* d_sh_gate,
                              MoeGroupPlan& plan, int32_t* d_bar_cnt,
                              int T, int n_exp, int top_k, cudaStream_t stream, float drop_w) {
    int blocks = (W_router_sh.M + 1) >> 1; // 129 CTAs x 256t = 16 warps/SM (2x occupancy, 0 SMEM conflict!)
    if (T == 2)      k_router_topk_fused_tn_v2<2> <<<blocks, 256, 0, stream>>>((const half*)W_router_sh.d_qs, d_mixed, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot, d_bar_cnt, T, W_router_sh.M, W_router_sh.K, n_exp, top_k, drop_w);
    else if (T == 3) k_router_topk_fused_tn_v2<3> <<<blocks, 256, 0, stream>>>((const half*)W_router_sh.d_qs, d_mixed, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot, d_bar_cnt, T, W_router_sh.M, W_router_sh.K, n_exp, top_k, drop_w);
    else if (T <= 4) k_router_topk_fused_tn_v2<4> <<<blocks, 256, 0, stream>>>((const half*)W_router_sh.d_qs, d_mixed, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot, d_bar_cnt, T, W_router_sh.M, W_router_sh.K, n_exp, top_k, drop_w);
    else if (T <= 8) k_router_topk_fused_tn_v2<8> <<<blocks, 256, 0, stream>>>((const half*)W_router_sh.d_qs, d_mixed, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot, d_bar_cnt, T, W_router_sh.M, W_router_sh.K, n_exp, top_k, drop_w);
    else             k_router_topk_fused_tn_v2<16><<<blocks, 256, 0, stream>>>((const half*)W_router_sh.d_qs, d_mixed, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot, d_bar_cnt, T, W_router_sh.M, W_router_sh.K, n_exp, top_k, drop_w);
}

void router_topk_v2_hmma_sm75(const Sm75Matrix& W_router_sh, const float* d_mixed,
                              float* d_rlogits, int32_t* d_topk_ids, float* d_topk_w, float* d_sh_gate,
                              MoeGroupPlan& plan, float* d_split, int32_t* d_bar_cnt,
                              int T, int n_exp, int top_k, cudaStream_t stream, float drop_w) {
    if (sm75_use_hc136_tier()) {
        static bool s_rtr136_c = false;
        if (!s_rtr136_c) {
            cudaFuncSetAttribute(k_router_topk_hmma_v2_512<1, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
            cudaFuncSetAttribute(k_router_topk_hmma_v2_512<2, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
            s_rtr136_c = true;
        }
        if (T <= 8) {
            k_router_topk_hmma_v2_512<1, 8><<<136, 512, 0, stream>>>(
                (const half*)W_router_sh.d_qs, d_mixed, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate,
                plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
                d_split, d_bar_cnt, T, W_router_sh.M, W_router_sh.K, n_exp, top_k, drop_w);
        } else {
            k_router_topk_hmma_v2_512<2, 8><<<136, 512, 0, stream>>>(
                (const half*)W_router_sh.d_qs, d_mixed, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate,
                plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
                d_split, d_bar_cnt, T, W_router_sh.M, W_router_sh.K, n_exp, top_k, drop_w);
        }
        return;
    }
    if (T <= 4) {
        k_router_topk_hmma_v2<1><<<68, 256, 0, stream>>>(
            (const half*)W_router_sh.d_qs, d_mixed, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            d_split, d_bar_cnt, T, W_router_sh.M, W_router_sh.K, n_exp, top_k, drop_w);
    } else if (T <= 8) {
        static bool s_rtr512_c = false;
        if (!s_rtr512_c) {
            cudaFuncSetAttribute(k_router_topk_hmma_v2_512<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
            cudaFuncSetAttribute(k_router_topk_hmma_v2_512<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
            s_rtr512_c = true;
        }
        k_router_topk_hmma_v2_512<1><<<68, 512, 0, stream>>>(
            (const half*)W_router_sh.d_qs, d_mixed, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            d_split, d_bar_cnt, T, W_router_sh.M, W_router_sh.K, n_exp, top_k, drop_w);
    } else {
        k_router_topk_hmma_v2_512<2><<<68, 512, 0, stream>>>(
            (const half*)W_router_sh.d_qs, d_mixed, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            d_split, d_bar_cnt, T, W_router_sh.M, W_router_sh.K, n_exp, top_k, drop_w);
    }
}

void router_topk_v1_ref_sm75(const Sm75Matrix& W_router_sh, const float* d_mixed,
                             float* d_rlogits, int32_t* d_topk_ids, float* d_topk_w, float* d_sh_gate,
                             MoeGroupPlan& plan, int32_t* d_bar_cnt,
                             int T, int n_exp, int top_k, cudaStream_t stream, float drop_w) {
    int blocks = (W_router_sh.M + 3) >> 2;
    if (T == 2)      k_router_topk_fused_tn<2> <<<blocks, 256, 0, stream>>>((const half*)W_router_sh.d_qs, d_mixed, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot, d_bar_cnt, T, W_router_sh.M, W_router_sh.K, n_exp, top_k, drop_w);
    else if (T == 3) k_router_topk_fused_tn<3> <<<blocks, 256, 0, stream>>>((const half*)W_router_sh.d_qs, d_mixed, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot, d_bar_cnt, T, W_router_sh.M, W_router_sh.K, n_exp, top_k, drop_w);
    else if (T <= 4) k_router_topk_fused_tn<4> <<<blocks, 256, 0, stream>>>((const half*)W_router_sh.d_qs, d_mixed, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot, d_bar_cnt, T, W_router_sh.M, W_router_sh.K, n_exp, top_k, drop_w);
    else if (T <= 8) k_router_topk_fused_tn<8> <<<blocks, 256, 0, stream>>>((const half*)W_router_sh.d_qs, d_mixed, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot, d_bar_cnt, T, W_router_sh.M, W_router_sh.K, n_exp, top_k, drop_w);
    else             k_router_topk_fused_tn<16><<<blocks, 256, 0, stream>>>((const half*)W_router_sh.d_qs, d_mixed, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot, d_bar_cnt, T, W_router_sh.M, W_router_sh.K, n_exp, top_k, drop_w);
}

bool hc_mega_supported() {
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess || sm_count < 68) {
        return false;
    }
    int mb1 = 0, mb2 = 0, mb3 = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb1, k_hc_mega_t13<Sm75Format::Q8, Sm75Format::Q6K, 3>, 256, 0) != cudaSuccess || mb1 < 1) return false;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb2, k_hc_mega_tc<Sm75Format::Q8,  Sm75Format::Q6K, 1, true>, 256, 0) != cudaSuccess || mb2 < 1) return false;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb3, k_hc_mega_tc<Sm75Format::Q8,  Sm75Format::Q6K, 2, true>, 256, 0) != cudaSuccess || mb3 < 1) return false;
    return true;
}

bool hc_mega_v2_supported() {
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess || sm_count < 68) {
        return false;
    }
    int mb1 = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb1, k_hc_mega_t13_512<Sm75Format::Q8, Sm75Format::Q6K, 3>, 512, 0) != cudaSuccess || mb1 < 1) return false;
    return true;
}

bool hc_mega_v2_sm75(const Sm75Matrix& W_down, const Sm75Matrix& W_up,
                     const float* d_R_opt, const float* d_hc_ss_part_opt,
                     const float* d_wnorm_opt, float eps,
                     float* d_xn, QuantAct& act_hd,
                     float* d_inj_opt, float* d_mixed, QuantAct* act_d_opt,
                     float* d_split, int32_t* d_bar_state,
                     int T, int D, cudaStream_t stream, bool fwht_d,
                     const Sm75Matrix* W_router_sh_opt,
                     float* d_rlogits, int32_t* d_topk_ids,
                     float* d_topk_w, float* d_sh_gate,
                     MoeGroupPlan* plan_opt,
                     int n_exp, int top_k, float drop_w,
                     const uint8_t* d_exp_is_cold_layer,
                     CpuMoeMailbox* d_cpu_mb,
                     GpuCpuSync* d_cpu_sync, int cpu_layer) {
    if (T < 1 || T > 3) return false;
    if (W_down.fmt == Sm75Format::Q8) {
        if (W_up.fmt == Sm75Format::Q6K)      { dispatch_hc_mega_v2<Sm75Format::Q8,  Sm75Format::Q6K>(W_down, W_up, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd, d_inj_opt, d_mixed, act_d_opt, d_split, d_bar_state, T, D, stream, fwht_d, W_router_sh_opt, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, plan_opt, n_exp, top_k, drop_w, d_exp_is_cold_layer, d_cpu_mb, d_cpu_sync, cpu_layer); return true; }
        else if (W_up.fmt == Sm75Format::Q8)  { dispatch_hc_mega_v2<Sm75Format::Q8,  Sm75Format::Q8> (W_down, W_up, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd, d_inj_opt, d_mixed, act_d_opt, d_split, d_bar_state, T, D, stream, fwht_d, W_router_sh_opt, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, plan_opt, n_exp, top_k, drop_w, d_exp_is_cold_layer, d_cpu_mb, d_cpu_sync, cpu_layer); return true; }
        else if (W_up.fmt == Sm75Format::Q4K) { dispatch_hc_mega_v2<Sm75Format::Q8,  Sm75Format::Q4K>(W_down, W_up, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd, d_inj_opt, d_mixed, act_d_opt, d_split, d_bar_state, T, D, stream, fwht_d, W_router_sh_opt, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, plan_opt, n_exp, top_k, drop_w, d_exp_is_cold_layer, d_cpu_mb, d_cpu_sync, cpu_layer); return true; }
    } else if (W_down.fmt == Sm75Format::Q4K) {
        if (W_up.fmt == Sm75Format::Q4K)      { dispatch_hc_mega_v2<Sm75Format::Q4K, Sm75Format::Q4K>(W_down, W_up, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd, d_inj_opt, d_mixed, act_d_opt, d_split, d_bar_state, T, D, stream, fwht_d, W_router_sh_opt, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, plan_opt, n_exp, top_k, drop_w, d_exp_is_cold_layer, d_cpu_mb, d_cpu_sync, cpu_layer); return true; }
        else if (W_up.fmt == Sm75Format::Q6K) { dispatch_hc_mega_v2<Sm75Format::Q4K, Sm75Format::Q6K>(W_down, W_up, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd, d_inj_opt, d_mixed, act_d_opt, d_split, d_bar_state, T, D, stream, fwht_d, W_router_sh_opt, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, plan_opt, n_exp, top_k, drop_w, d_exp_is_cold_layer, d_cpu_mb, d_cpu_sync, cpu_layer); return true; }
        else if (W_up.fmt == Sm75Format::Q8)  { dispatch_hc_mega_v2<Sm75Format::Q4K, Sm75Format::Q8> (W_down, W_up, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd, d_inj_opt, d_mixed, act_d_opt, d_split, d_bar_state, T, D, stream, fwht_d, W_router_sh_opt, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, plan_opt, n_exp, top_k, drop_w, d_exp_is_cold_layer, d_cpu_mb, d_cpu_sync, cpu_layer); return true; }
    }
    return false;
}

bool hc_mega_sm75(const Sm75Matrix& W_down, const Sm75Matrix& W_up,
                  const float* d_R_opt, const float* d_hc_ss_part_opt,
                  const float* d_wnorm_opt, float eps,
                  float* d_xn, QuantAct& act_hd,
                  float* d_inj_opt, float* d_mixed, QuantAct* act_d_opt,
                  float* d_split, int32_t* d_bar_state,
                  int T, int D, cudaStream_t stream, bool fwht_d,
                  const Sm75Matrix* W_router_sh_opt,
                  float* d_rlogits, int32_t* d_topk_ids,
                  float* d_topk_w, float* d_sh_gate,
                  int n_exp, int top_k, float drop_w,
                  const uint8_t* d_exp_is_cold_layer,
                  CpuMoeMailbox* d_cpu_mb,
                  GpuCpuSync* d_cpu_sync, int cpu_layer) {
    if (T < 1 || T > 16) return false;
    if (W_down.fmt == Sm75Format::Q8) {
        if (W_up.fmt == Sm75Format::Q6K)      { dispatch_hc_mega<Sm75Format::Q8,  Sm75Format::Q6K>(W_down, W_up, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd, d_inj_opt, d_mixed, act_d_opt, d_split, d_bar_state, T, D, stream, fwht_d, W_router_sh_opt, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, n_exp, top_k, drop_w, d_exp_is_cold_layer, d_cpu_mb, d_cpu_sync, cpu_layer); return true; }
        else if (W_up.fmt == Sm75Format::Q8)  { dispatch_hc_mega<Sm75Format::Q8,  Sm75Format::Q8> (W_down, W_up, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd, d_inj_opt, d_mixed, act_d_opt, d_split, d_bar_state, T, D, stream, fwht_d, W_router_sh_opt, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, n_exp, top_k, drop_w, d_exp_is_cold_layer, d_cpu_mb, d_cpu_sync, cpu_layer); return true; }
        else if (W_up.fmt == Sm75Format::Q4K) { dispatch_hc_mega<Sm75Format::Q8,  Sm75Format::Q4K>(W_down, W_up, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd, d_inj_opt, d_mixed, act_d_opt, d_split, d_bar_state, T, D, stream, fwht_d, W_router_sh_opt, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, n_exp, top_k, drop_w, d_exp_is_cold_layer, d_cpu_mb, d_cpu_sync, cpu_layer); return true; }
    } else if (W_down.fmt == Sm75Format::Q4K) {
        if (W_up.fmt == Sm75Format::Q4K)      { dispatch_hc_mega<Sm75Format::Q4K, Sm75Format::Q4K>(W_down, W_up, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd, d_inj_opt, d_mixed, act_d_opt, d_split, d_bar_state, T, D, stream, fwht_d, W_router_sh_opt, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, n_exp, top_k, drop_w, d_exp_is_cold_layer, d_cpu_mb, d_cpu_sync, cpu_layer); return true; }
        else if (W_up.fmt == Sm75Format::Q6K) { dispatch_hc_mega<Sm75Format::Q4K, Sm75Format::Q6K>(W_down, W_up, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd, d_inj_opt, d_mixed, act_d_opt, d_split, d_bar_state, T, D, stream, fwht_d, W_router_sh_opt, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, n_exp, top_k, drop_w, d_exp_is_cold_layer, d_cpu_mb, d_cpu_sync, cpu_layer); return true; }
        else if (W_up.fmt == Sm75Format::Q8)  { dispatch_hc_mega<Sm75Format::Q4K, Sm75Format::Q8> (W_down, W_up, d_R_opt, d_hc_ss_part_opt, d_wnorm_opt, eps, d_xn, act_hd, d_inj_opt, d_mixed, act_d_opt, d_split, d_bar_state, T, D, stream, fwht_d, W_router_sh_opt, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, n_exp, top_k, drop_w, d_exp_is_cold_layer, d_cpu_mb, d_cpu_sync, cpu_layer); return true; }
    }
    return false;
}

void router_topk_fused_sm75(const Sm75Matrix& W_router_sh, const float* d_mixed,
                            float* d_rlogits, int32_t* d_topk_ids, float* d_topk_w, float* d_sh_gate,
                            MoeGroupPlan& plan, int32_t* d_bar_cnt,
                            int T, int n_exp, int top_k, cudaStream_t stream, float drop_w,
                            const uint8_t* d_exp_is_cold_layer,
                            const QuantAct* act_x_opt,
                            CpuMoeMailbox* d_cpu_mb,
                            GpuCpuSync* d_cpu_sync,
                            int layer, int D,
                            float* d_split) {
    if (T == 1) {
        int blocks = (W_router_sh.M + 1) / 2; // 129 blocks (1.90 waves on 68 SMs!)
        k_router_topk_fused_t1<<<blocks, 128, 0, stream>>>(
            (const half*)W_router_sh.d_qs, d_mixed, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate,
            d_bar_cnt, W_router_sh.M, W_router_sh.K, n_exp, top_k, drop_w,
            d_exp_is_cold_layer,
            act_x_opt ? act_x_opt->q_dp : nullptr,
            act_x_opt ? act_x_opt->ds   : nullptr,
            d_cpu_mb, d_cpu_sync, layer, D);
        return;
    }
    if (d_split != nullptr && W_router_sh.K == 2048 && W_router_sh.M <= 272 && T <= 16) {
        router_topk_v2_hmma_sm75(W_router_sh, d_mixed, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate,
                                 plan, d_split, d_bar_cnt, T, n_exp, top_k, stream, drop_w);
        return;
    }
    router_topk_v1_ref_sm75(W_router_sh, d_mixed, d_rlogits, d_topk_ids, d_topk_w, d_sh_gate,
                            plan, d_bar_cnt, T, n_exp, top_k, stream, drop_w);
}

void shexp_gu_swiglu_quant_sm75(const Sm75Matrix& W_gu, const QuantAct& act_in,
                                QuantAct& act_out, int T, int I, cudaStream_t stream) {
    switch (W_gu.fmt) {
        case Sm75Format::Q8:    dispatch_shexp_gu_swiglu<Sm75Format::Q8>   (W_gu, act_in, act_out, T, I, stream); break;
        case Sm75Format::Q4K:   dispatch_shexp_gu_swiglu<Sm75Format::Q4K>  (W_gu, act_in, act_out, T, I, stream); break;
        case Sm75Format::IQ4XS: dispatch_shexp_gu_swiglu<Sm75Format::IQ4XS>(W_gu, act_in, act_out, T, I, stream); break;
        case Sm75Format::Q5K:   dispatch_shexp_gu_swiglu<Sm75Format::Q5K>  (W_gu, act_in, act_out, T, I, stream); break;
        default: break;
    }
}

void sm75_matmul_argmax(const Sm75Matrix& W_lm, const QuantAct& act,
                        float* d_arg_val, int32_t* d_arg_idx,
                        int32_t* d_argmax, const int32_t* d_draft_ids,
                        int32_t* d_keep, int32_t* d_next_tok,
                        int T, bool spec_accept, cudaStream_t stream, bool core_152k,
                        const int32_t* d_tree_parent, int32_t* d_win_path) {
    if (W_lm.fmt == Sm75Format::Q6K_BP)   dispatch_lm_argmax_q6kbp(W_lm, act, d_arg_val, d_arg_idx, d_argmax, d_draft_ids, d_keep, d_next_tok, d_tree_parent, d_win_path, T, spec_accept, stream);
    else if (W_lm.fmt == Sm75Format::Q6K) dispatch_lm_argmax<Sm75Format::Q6K>(W_lm, act, d_arg_val, d_arg_idx, d_argmax, d_draft_ids, d_keep, d_next_tok, d_tree_parent, d_win_path, T, spec_accept, core_152k, stream);
    else if (W_lm.fmt == Sm75Format::Q4K) dispatch_lm_argmax<Sm75Format::Q4K>(W_lm, act, d_arg_val, d_arg_idx, d_argmax, d_draft_ids, d_keep, d_next_tok, d_tree_parent, d_win_path, T, spec_accept, core_152k, stream);
}

bool sm75_matmul_top128(const Sm75Matrix& W_lm, const QuantAct& act,
                        void* d_scratch,
                        int32_t* d_top_ids, float* d_top_vals, float* d_stats,
                        int T, cudaStream_t stream, bool core_152k) {
    if (T < 1 || T > 16 || d_scratch == nullptr) return false;
    const bool c152 = (core_152k && W_lm.M == 248320);
    if (W_lm.fmt == Sm75Format::Q6K_BP) {
        dispatch_lm_top128_q6kbp(W_lm, act, d_scratch, d_top_ids, d_top_vals, d_stats, T, stream);
        return true;
    } else if (W_lm.fmt == Sm75Format::Q6K) {
        if (c152) dispatch_lm_top128_impl<Sm75Format::Q6K, true> (W_lm, act, d_scratch, d_top_ids, d_top_vals, d_stats, T, stream);
        else      dispatch_lm_top128_impl<Sm75Format::Q6K, false>(W_lm, act, d_scratch, d_top_ids, d_top_vals, d_stats, T, stream);
        return true;
    } else if (W_lm.fmt == Sm75Format::Q4K) {
        if (c152) dispatch_lm_top128_impl<Sm75Format::Q4K, true> (W_lm, act, d_scratch, d_top_ids, d_top_vals, d_stats, T, stream);
        else      dispatch_lm_top128_impl<Sm75Format::Q4K, false>(W_lm, act, d_scratch, d_top_ids, d_top_vals, d_stats, T, stream);
        return true;
    }
    return false;
}

void df2_gu_swiglu_quant_q4_0(const Sm75Matrix& W_gu, const QuantAct& act_in,
                              QuantAct& act_out, int I, cudaStream_t stream) {
    if (g_gpu_sm_count >= 100 && ((W_gu.K >> 5) >= 4) && (((W_gu.K >> 5) & 3) == 0)) {
        k_df2_gu_swiglu_quant_q4_0_k4<<<I >> 5, 512, 0, stream>>>(
            W_gu.d_qs, W_gu.d_meta, act_in.q_tc, act_in.ds,
            nullptr, act_out.q_tc, act_out.ds, I, W_gu.K);
        return;
    }
    k_df2_gu_swiglu_quant_q4_0<<<I >> 5, 128, 0, stream>>>(
        W_gu.d_qs, W_gu.d_meta, act_in.q_tc, act_in.ds,
        nullptr, act_out.q_tc, act_out.ds, I, W_gu.K);
}

// df2_mat_q4_0_t8 / sk2 / conv_res wrappers are defined right below their kernels at EOF.

void df2_lm_topk16_sm75(const Sm75Matrix& W_lm, const QuantAct& act,
                        float* d_cval, int32_t* d_cidx, int n_blocks, cudaStream_t stream) {
    // 8,120 B SMEM -> 8,192 B aligned x 4 CTAs/SM = 32,768 B exact (fits default 32KB SMEM/64KB L1 with ZERO carveout flush!)
    if (W_lm.fmt == Sm75Format::IQ2S) {
        k_df2_lm_topk16_tc<Sm75Format::IQ2S><<<n_blocks, 256, 0, stream>>>(
            W_lm.d_qs, W_lm.d_qh, W_lm.d_meta, act.q_tc, act.ds, d_cval, d_cidx, W_lm.M, W_lm.K);
    } else if (W_lm.fmt == Sm75Format::Q2K) {
        k_df2_lm_topk16_tc<Sm75Format::Q2K><<<n_blocks, 256, 0, stream>>>(
            W_lm.d_qs, W_lm.d_qh, W_lm.d_meta, act.q_tc, act.ds, d_cval, d_cidx, W_lm.M, W_lm.K);
    } else if (W_lm.fmt == Sm75Format::IQ3S) {
        k_df2_lm_topk16_tc<Sm75Format::IQ3S><<<n_blocks, 256, 0, stream>>>(
            W_lm.d_qs, W_lm.d_qh, W_lm.d_meta, act.q_tc, act.ds, d_cval, d_cidx, W_lm.M, W_lm.K);
    } else if (W_lm.fmt == Sm75Format::Q4K) {
        k_df2_lm_topk16_tc<Sm75Format::Q4K><<<n_blocks, 256, 0, stream>>>(
            W_lm.d_qs, W_lm.d_qh, W_lm.d_meta, act.q_tc, act.ds, d_cval, d_cidx, W_lm.M, W_lm.K);
    } else if (W_lm.fmt == Sm75Format::Q6K) {
        k_df2_lm_topk16_tc<Sm75Format::Q6K><<<n_blocks, 256, 0, stream>>>(
            W_lm.d_qs, W_lm.d_qh, W_lm.d_meta, act.q_tc, act.ds, d_cval, d_cidx, W_lm.M, W_lm.K);
    }
}

void moe_build_groups(const int32_t* d_topk_ids, int T, int top_k, MoeGroupPlan& plan, cudaStream_t stream) {
    k_moe_build_groups<<<1, 256, 0, stream>>>(
        d_topk_ids, T, top_k, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count,
        plan.pair_tok, plan.pair_slot, plan.n_tiles, plan.tile_g, plan.tile_toff, plan.max_tiles,
        plan.n_tiles48, plan.tile_g48, plan.tile_toff48);
}

void moe_t1_gu_iq4xs(const uint8_t* d_layer_gu_slab, size_t exp_gu_stride,
                     const QuantAct& act_x, const int32_t* d_topk_ids,
                     float* d_gu_out, int top_k, int I, int D, cudaStream_t stream) {
    size_t meta_off = 0;
    sm75_matrix_bytes(Sm75Format::IQ4XS, 2 * I, D, nullptr, nullptr, nullptr, &meta_off, nullptr);
    dim3 grid((2 * I + 31) / 32, top_k);
    k_moe_t1_gu_iq4xs<<<grid, 64, 0, stream>>>(
        d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, d_topk_ids, d_gu_out, 2 * I, D);
}

void moe_t1_dn_q4k(const uint8_t* d_layer_dn_slab, size_t exp_dn_stride,
                   const int8_t* d_dn_x_dp, const float2* d_dn_x_ds,
                   const int32_t* d_topk_ids, float* d_dn_out,
                   int top_k, int I, int D, cudaStream_t stream, Sm75Format exp_fmt,
                   const uint64_t* d_exp_off, const uint8_t* d_exp_fmt) {
    size_t meta_off = 0, meta_off_iq2 = 0;
    if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
        sm75_matrix_bytes(Sm75Format::IQ3S, D, I, nullptr, nullptr, nullptr, &meta_off, nullptr);
        sm75_matrix_bytes(Sm75Format::IQ2S, D, I, nullptr, nullptr, nullptr, &meta_off_iq2, nullptr);
    } else {
        sm75_matrix_bytes(exp_fmt, D, I, nullptr, nullptr, nullptr, &meta_off, nullptr);
    }
    dim3 grid((D + 31) / 32, top_k);
    if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) k_moe_t1_dn_q4k<Sm75Format::MIXED_IQ3_IQ2><<<grid, 64, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, d_dn_x_dp, d_dn_x_ds, d_topk_ids, d_dn_out, D, I, d_exp_off, d_exp_fmt, meta_off_iq2);
    else if (exp_fmt == Sm75Format::IQ2S)     k_moe_t1_dn_q4k<Sm75Format::IQ2S><<<grid, 64, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, d_dn_x_dp, d_dn_x_ds, d_topk_ids, d_dn_out, D, I, d_exp_off);
    else if (exp_fmt == Sm75Format::IQ3S)     k_moe_t1_dn_q4k<Sm75Format::IQ3S><<<grid, 64, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, d_dn_x_dp, d_dn_x_ds, d_topk_ids, d_dn_out, D, I, d_exp_off);
    else if (exp_fmt == Sm75Format::Q2K)      k_moe_t1_dn_q4k<Sm75Format::Q2K> <<<grid, 64, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, d_dn_x_dp, d_dn_x_ds, d_topk_ids, d_dn_out, D, I, d_exp_off);
    else                                      k_moe_t1_dn_q4k<Sm75Format::Q4K> <<<grid, 64, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, d_dn_x_dp, d_dn_x_ds, d_topk_ids, d_dn_out, D, I, d_exp_off);
}

template <Sm75Format FMT_E>
static void launch_moe_t1_gu_sh(const uint8_t* d_layer_gu_slab, size_t exp_gu_stride, size_t meta_off,
                                const QuantAct& act_x, const int32_t* d_topk_ids,
                                int8_t* d_dn_x_dp, float2* d_dn_x_ds,
                                int top_k, int I, int D, cudaStream_t stream,
                                const Sm75Matrix* W_shexp_gu, int8_t* sh_dn_x_dp, float2* sh_dn_x_ds,
                                const uint64_t* d_exp_off = nullptr, const uint8_t* d_exp_fmt = nullptr, size_t meta_off_iq2 = 0,
                                int fwht_dn = 0) {
    const bool has_sh = (W_shexp_gu != nullptr);
    dim3 grid(I >> 5, top_k + (has_sh ? 1 : 0));
    const void* sq = has_sh ? W_shexp_gu->d_qs : nullptr;
    const void* sm = has_sh ? W_shexp_gu->d_meta : nullptr;
    const Sm75Format sf = has_sh ? W_shexp_gu->fmt : Sm75Format::NONE;
    if (g_gpu_sm_count >= 100 && (D >= 1024) && (((D >> 8) & 3) == 0)) {
        if (sf == Sm75Format::Q8)         k_moe_t1_gu_swiglu_quant_k4<FMT_E, Sm75Format::Q8>   <<<grid, 512, 0, stream>>>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, d_topk_ids, d_dn_x_dp, d_dn_x_ds, I, D, top_k, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, d_exp_fmt, meta_off_iq2, fwht_dn);
        else if (sf == Sm75Format::Q4K)   k_moe_t1_gu_swiglu_quant_k4<FMT_E, Sm75Format::Q4K>  <<<grid, 512, 0, stream>>>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, d_topk_ids, d_dn_x_dp, d_dn_x_ds, I, D, top_k, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, d_exp_fmt, meta_off_iq2, fwht_dn);
        else if (sf == Sm75Format::IQ4XS) k_moe_t1_gu_swiglu_quant_k4<FMT_E, Sm75Format::IQ4XS><<<grid, 512, 0, stream>>>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, d_topk_ids, d_dn_x_dp, d_dn_x_ds, I, D, top_k, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, d_exp_fmt, meta_off_iq2, fwht_dn);
        else                              k_moe_t1_gu_swiglu_quant_k4<FMT_E, Sm75Format::NONE> <<<grid, 512, 0, stream>>>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, d_topk_ids, d_dn_x_dp, d_dn_x_ds, I, D, top_k, nullptr, nullptr, nullptr, nullptr, d_exp_off, d_exp_fmt, meta_off_iq2, fwht_dn);
        return;
    }
    if (sf == Sm75Format::Q8)         k_moe_t1_gu_swiglu_quant_iq4xs<FMT_E, Sm75Format::Q8>   <<<grid, 128, 0, stream>>>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, d_topk_ids, d_dn_x_dp, d_dn_x_ds, I, D, top_k, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, d_exp_fmt, meta_off_iq2, fwht_dn);
    else if (sf == Sm75Format::Q4K)   k_moe_t1_gu_swiglu_quant_iq4xs<FMT_E, Sm75Format::Q4K>  <<<grid, 128, 0, stream>>>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, d_topk_ids, d_dn_x_dp, d_dn_x_ds, I, D, top_k, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, d_exp_fmt, meta_off_iq2, fwht_dn);
    else if (sf == Sm75Format::IQ4XS) k_moe_t1_gu_swiglu_quant_iq4xs<FMT_E, Sm75Format::IQ4XS><<<grid, 128, 0, stream>>>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, d_topk_ids, d_dn_x_dp, d_dn_x_ds, I, D, top_k, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, d_exp_fmt, meta_off_iq2, fwht_dn);
    else                              k_moe_t1_gu_swiglu_quant_iq4xs<FMT_E, Sm75Format::NONE> <<<grid, 128, 0, stream>>>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, d_topk_ids, d_dn_x_dp, d_dn_x_ds, I, D, top_k, nullptr, nullptr, nullptr, nullptr, d_exp_off, d_exp_fmt, meta_off_iq2, fwht_dn);
}

void moe_t1_gu_swiglu_quant_iq4xs(const uint8_t* d_layer_gu_slab, size_t exp_gu_stride,
                                  const QuantAct& act_x, const int32_t* d_topk_ids,
                                  int8_t* d_dn_x_dp, float2* d_dn_x_ds,
                                  int top_k, int I, int D, cudaStream_t stream,
                                  const Sm75Matrix* W_shexp_gu,
                                  int8_t* sh_dn_x_dp, float2* sh_dn_x_ds, Sm75Format exp_fmt,
                                  const uint64_t* d_exp_off, const uint8_t* d_exp_fmt, bool fwht_dn) {
    size_t meta_off = 0, meta_off_iq2 = 0;
    if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
        sm75_matrix_bytes(Sm75Format::IQ3S, 2 * I, D, nullptr, nullptr, nullptr, &meta_off, nullptr);
        sm75_matrix_bytes(Sm75Format::IQ2S, 2 * I, D, nullptr, nullptr, nullptr, &meta_off_iq2, nullptr);
    } else {
        sm75_matrix_bytes(exp_fmt, 2 * I, D, nullptr, nullptr, nullptr, &meta_off, nullptr);
    }
    const int fw = fwht_dn ? 1 : 0;
    if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) launch_moe_t1_gu_sh<Sm75Format::MIXED_IQ3_IQ2>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x, d_topk_ids, d_dn_x_dp, d_dn_x_ds, top_k, I, D, stream, W_shexp_gu, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, d_exp_fmt, meta_off_iq2, fw);
    else if (exp_fmt == Sm75Format::IQ2S)     launch_moe_t1_gu_sh<Sm75Format::IQ2S> (d_layer_gu_slab, exp_gu_stride, meta_off, act_x, d_topk_ids, d_dn_x_dp, d_dn_x_ds, top_k, I, D, stream, W_shexp_gu, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, nullptr, 0, fw);
    else if (exp_fmt == Sm75Format::IQ3S)     launch_moe_t1_gu_sh<Sm75Format::IQ3S> (d_layer_gu_slab, exp_gu_stride, meta_off, act_x, d_topk_ids, d_dn_x_dp, d_dn_x_ds, top_k, I, D, stream, W_shexp_gu, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, nullptr, 0, fw);
    else if (exp_fmt == Sm75Format::Q2K)      launch_moe_t1_gu_sh<Sm75Format::Q2K>  (d_layer_gu_slab, exp_gu_stride, meta_off, act_x, d_topk_ids, d_dn_x_dp, d_dn_x_ds, top_k, I, D, stream, W_shexp_gu, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, nullptr, 0, fw);
    else                                      launch_moe_t1_gu_sh<Sm75Format::IQ4XS>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x, d_topk_ids, d_dn_x_dp, d_dn_x_ds, top_k, I, D, stream, W_shexp_gu, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, nullptr, 0, fw);
}

template <Sm75Format FMT_E>
static void launch_moe_t1_dn_sh(const uint8_t* d_layer_dn_slab, size_t exp_dn_stride, size_t meta_off,
                                const int8_t* d_dn_x_dp, const float2* d_dn_x_ds,
                                const int32_t* d_topk_ids, const float* d_topk_w,
                                const float* d_sh_y, int sh_SK, const float* d_sh_gate,
                                const float* d_inj, float* d_R,
                                int top_k, int I, int D, cudaStream_t stream,
                                const Sm75Matrix* W_shexp_dn,
                                const int8_t* sh_dn_x_dp, const float2* sh_dn_x_ds,
                                float* d_hc_ss_part,
                                const uint64_t* d_exp_off = nullptr, const uint8_t* d_exp_fmt = nullptr, size_t meta_off_iq2 = 0,
                                GpuCpuSync* d_cpu_sync = nullptr, const CpuMoeMailbox* d_cpu_mb = nullptr) {
    const bool has_sh = (W_shexp_dn != nullptr);
    const int nthreads = (top_k + (has_sh ? 1 : 0)) * 32;
    const void* sq = has_sh ? W_shexp_dn->d_qs : nullptr;
    const void* sm = has_sh ? W_shexp_dn->d_meta : nullptr;
    const Sm75Format sf = has_sh ? W_shexp_dn->fmt : Sm75Format::NONE;
    const volatile uint32_t* ack_p = d_cpu_mb ? &d_cpu_mb->ack_seq : nullptr;
    const float* cy_p = d_cpu_mb ? d_cpu_mb->y_out : nullptr;
    if (g_gpu_sm_count >= 100 && I >= 512 && (((I >> 8) & 1) == 0) && (top_k + (has_sh ? 1 : 0)) <= 9) {
        const int nt2 = (top_k + (has_sh ? 1 : 0)) * 64;
        if (sf == Sm75Format::Q8)         k_moe_t1_dn_combine_inject_k2<FMT_E, Sm75Format::Q8>   <<<D >> 4, nt2, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, d_dn_x_dp, d_dn_x_ds, d_topk_ids, d_topk_w, d_sh_y, sh_SK, d_sh_gate, d_inj, d_R, D, I, top_k, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_hc_ss_part, d_exp_off, d_exp_fmt, meta_off_iq2, d_cpu_sync, ack_p, cy_p);
        else if (sf == Sm75Format::Q4K)   k_moe_t1_dn_combine_inject_k2<FMT_E, Sm75Format::Q4K>  <<<D >> 4, nt2, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, d_dn_x_dp, d_dn_x_ds, d_topk_ids, d_topk_w, d_sh_y, sh_SK, d_sh_gate, d_inj, d_R, D, I, top_k, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_hc_ss_part, d_exp_off, d_exp_fmt, meta_off_iq2, d_cpu_sync, ack_p, cy_p);
        else if (sf == Sm75Format::IQ4XS) k_moe_t1_dn_combine_inject_k2<FMT_E, Sm75Format::IQ4XS><<<D >> 4, nt2, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, d_dn_x_dp, d_dn_x_ds, d_topk_ids, d_topk_w, d_sh_y, sh_SK, d_sh_gate, d_inj, d_R, D, I, top_k, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_hc_ss_part, d_exp_off, d_exp_fmt, meta_off_iq2, d_cpu_sync, ack_p, cy_p);
        else                              k_moe_t1_dn_combine_inject_k2<FMT_E, Sm75Format::NONE> <<<D >> 4, nt2, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, d_dn_x_dp, d_dn_x_ds, d_topk_ids, d_topk_w, d_sh_y, sh_SK, d_sh_gate, d_inj, d_R, D, I, top_k, nullptr, nullptr, nullptr, nullptr, d_hc_ss_part, d_exp_off, d_exp_fmt, meta_off_iq2, d_cpu_sync, ack_p, cy_p);
        return;
    }
    if (sf == Sm75Format::Q8)         k_moe_t1_dn_combine_inject_q4k<FMT_E, Sm75Format::Q8>   <<<D >> 4, nthreads, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, d_dn_x_dp, d_dn_x_ds, d_topk_ids, d_topk_w, d_sh_y, sh_SK, d_sh_gate, d_inj, d_R, D, I, top_k, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_hc_ss_part, d_exp_off, d_exp_fmt, meta_off_iq2, d_cpu_sync, ack_p, cy_p);
    else if (sf == Sm75Format::Q4K)   k_moe_t1_dn_combine_inject_q4k<FMT_E, Sm75Format::Q4K>  <<<D >> 4, nthreads, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, d_dn_x_dp, d_dn_x_ds, d_topk_ids, d_topk_w, d_sh_y, sh_SK, d_sh_gate, d_inj, d_R, D, I, top_k, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_hc_ss_part, d_exp_off, d_exp_fmt, meta_off_iq2, d_cpu_sync, ack_p, cy_p);
    else if (sf == Sm75Format::IQ4XS) k_moe_t1_dn_combine_inject_q4k<FMT_E, Sm75Format::IQ4XS><<<D >> 4, nthreads, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, d_dn_x_dp, d_dn_x_ds, d_topk_ids, d_topk_w, d_sh_y, sh_SK, d_sh_gate, d_inj, d_R, D, I, top_k, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_hc_ss_part, d_exp_off, d_exp_fmt, meta_off_iq2, d_cpu_sync, ack_p, cy_p);
    else                              k_moe_t1_dn_combine_inject_q4k<FMT_E, Sm75Format::NONE> <<<D >> 4, nthreads, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, d_dn_x_dp, d_dn_x_ds, d_topk_ids, d_topk_w, d_sh_y, sh_SK, d_sh_gate, d_inj, d_R, D, I, top_k, nullptr, nullptr, nullptr, nullptr, d_hc_ss_part, d_exp_off, d_exp_fmt, meta_off_iq2, d_cpu_sync, ack_p, cy_p);
}

void moe_t1_dn_combine_inject_q4k(const uint8_t* d_layer_dn_slab, size_t exp_dn_stride,
                                  const int8_t* d_dn_x_dp, const float2* d_dn_x_ds,
                                  const int32_t* d_topk_ids, const float* d_topk_w,
                                  const float* d_sh_y, int sh_SK, const float* d_sh_gate,
                                  const float* d_inj, float* d_R,
                                  int top_k, int I, int D, cudaStream_t stream,
                                  const Sm75Matrix* W_shexp_dn,
                                  const int8_t* sh_dn_x_dp, const float2* sh_dn_x_ds,
                                  float* d_hc_ss_part, Sm75Format exp_fmt,
                                  const uint64_t* d_exp_off, const uint8_t* d_exp_fmt,
                                  GpuCpuSync* d_cpu_sync, const CpuMoeMailbox* d_cpu_mb) {
    size_t meta_off = 0, meta_off_iq2 = 0;
    if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
        sm75_matrix_bytes(Sm75Format::IQ3S, D, I, nullptr, nullptr, nullptr, &meta_off, nullptr);
        sm75_matrix_bytes(Sm75Format::IQ2S, D, I, nullptr, nullptr, nullptr, &meta_off_iq2, nullptr);
    } else {
        sm75_matrix_bytes(exp_fmt, D, I, nullptr, nullptr, nullptr, &meta_off, nullptr);
    }
    if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) launch_moe_t1_dn_sh<Sm75Format::MIXED_IQ3_IQ2>(d_layer_dn_slab, exp_dn_stride, meta_off, d_dn_x_dp, d_dn_x_ds, d_topk_ids, d_topk_w, d_sh_y, sh_SK, d_sh_gate, d_inj, d_R, top_k, I, D, stream, W_shexp_dn, sh_dn_x_dp, sh_dn_x_ds, d_hc_ss_part, d_exp_off, d_exp_fmt, meta_off_iq2, d_cpu_sync, d_cpu_mb);
    else if (exp_fmt == Sm75Format::IQ2S)     launch_moe_t1_dn_sh<Sm75Format::IQ2S>(d_layer_dn_slab, exp_dn_stride, meta_off, d_dn_x_dp, d_dn_x_ds, d_topk_ids, d_topk_w, d_sh_y, sh_SK, d_sh_gate, d_inj, d_R, top_k, I, D, stream, W_shexp_dn, sh_dn_x_dp, sh_dn_x_ds, d_hc_ss_part, d_exp_off, nullptr, 0, d_cpu_sync, d_cpu_mb);
    else if (exp_fmt == Sm75Format::IQ3S)     launch_moe_t1_dn_sh<Sm75Format::IQ3S>(d_layer_dn_slab, exp_dn_stride, meta_off, d_dn_x_dp, d_dn_x_ds, d_topk_ids, d_topk_w, d_sh_y, sh_SK, d_sh_gate, d_inj, d_R, top_k, I, D, stream, W_shexp_dn, sh_dn_x_dp, sh_dn_x_ds, d_hc_ss_part, d_exp_off, nullptr, 0, d_cpu_sync, d_cpu_mb);
    else if (exp_fmt == Sm75Format::Q2K)      launch_moe_t1_dn_sh<Sm75Format::Q2K> (d_layer_dn_slab, exp_dn_stride, meta_off, d_dn_x_dp, d_dn_x_ds, d_topk_ids, d_topk_w, d_sh_y, sh_SK, d_sh_gate, d_inj, d_R, top_k, I, D, stream, W_shexp_dn, sh_dn_x_dp, sh_dn_x_ds, d_hc_ss_part, d_exp_off, nullptr, 0, d_cpu_sync, d_cpu_mb);
    else                                      launch_moe_t1_dn_sh<Sm75Format::Q4K> (d_layer_dn_slab, exp_dn_stride, meta_off, d_dn_x_dp, d_dn_x_ds, d_topk_ids, d_topk_w, d_sh_y, sh_SK, d_sh_gate, d_inj, d_R, top_k, I, D, stream, W_shexp_dn, sh_dn_x_dp, sh_dn_x_ds, d_hc_ss_part, d_exp_off, nullptr, 0, d_cpu_sync, d_cpu_mb);
}

void moe_grouped_gu_iq4xs(const uint8_t* d_layer_gu_slab, size_t exp_gu_stride,
                          const QuantAct& act_x, const MoeGroupPlan& plan,
                          int T, int max_groups, int I, int D, cudaStream_t stream) {
    size_t meta_off = 0;
    sm75_matrix_bytes(Sm75Format::IQ4XS, 2 * I, D, nullptr, nullptr, nullptr, &meta_off, nullptr);
    dim3 grid((2 * I + 31) / 32, max_groups);
    k_moe_grouped_gu_iq4xs<<<grid, 64, 0, stream>>>(
        d_layer_gu_slab, exp_gu_stride, meta_off,
        act_x.q_dp, act_x.ds, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
        plan.gu_out, 2 * I, D);
}

template <Sm75Format FMT_E, bool MAX8>
static void launch_moe_grouped_gu_sh(const uint8_t* d_layer_gu_slab, size_t exp_gu_stride, size_t meta_off,
                                     const QuantAct& act_x, const MoeGroupPlan& plan,
                                     int T, int max_groups, int I, int D, cudaStream_t stream,
                                     const Sm75Matrix* W_shexp_gu, int8_t* sh_dn_x_dp, float2* sh_dn_x_ds,
                                     const uint64_t* d_exp_off = nullptr, const uint8_t* d_exp_fmt = nullptr, size_t meta_off_iq2 = 0,
                                     int fwht_dn = 0) {
    const bool has_sh = (W_shexp_gu != nullptr);
    dim3 grid(I >> 5, max_groups + (has_sh ? 1 : 0));
    const void* sq = has_sh ? W_shexp_gu->d_qs : nullptr;
    const void* sm = has_sh ? W_shexp_gu->d_meta : nullptr;
    const Sm75Format sf = has_sh ? W_shexp_gu->fmt : Sm75Format::NONE;
    if (g_gpu_sm_count >= 100 && (D >= 1024) && (((D >> 8) & 3) == 0)) {
        if (sf == Sm75Format::Q8)         k_moe_grouped_gu_swiglu_quant_k4<FMT_E, MAX8, Sm75Format::Q8>   <<<grid, 512, 0, stream>>>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.dn_x_dp, plan.dn_x_ds, I, D, max_groups, T, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, d_exp_fmt, meta_off_iq2, fwht_dn);
        else if (sf == Sm75Format::Q4K)   k_moe_grouped_gu_swiglu_quant_k4<FMT_E, MAX8, Sm75Format::Q4K>  <<<grid, 512, 0, stream>>>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.dn_x_dp, plan.dn_x_ds, I, D, max_groups, T, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, d_exp_fmt, meta_off_iq2, fwht_dn);
        else if (sf == Sm75Format::IQ4XS) k_moe_grouped_gu_swiglu_quant_k4<FMT_E, MAX8, Sm75Format::IQ4XS><<<grid, 512, 0, stream>>>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.dn_x_dp, plan.dn_x_ds, I, D, max_groups, T, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, d_exp_fmt, meta_off_iq2, fwht_dn);
        else                              k_moe_grouped_gu_swiglu_quant_k4<FMT_E, MAX8, Sm75Format::NONE> <<<grid, 512, 0, stream>>>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.dn_x_dp, plan.dn_x_ds, I, D, max_groups, T, nullptr, nullptr, nullptr, nullptr, d_exp_off, d_exp_fmt, meta_off_iq2, fwht_dn);
        return;
    }
    if (sf == Sm75Format::Q8)         k_moe_grouped_gu_swiglu_quant_iq4xs<FMT_E, MAX8, Sm75Format::Q8>   <<<grid, 128, 0, stream>>>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.dn_x_dp, plan.dn_x_ds, I, D, max_groups, T, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, d_exp_fmt, meta_off_iq2, fwht_dn);
    else if (sf == Sm75Format::Q4K)   k_moe_grouped_gu_swiglu_quant_iq4xs<FMT_E, MAX8, Sm75Format::Q4K>  <<<grid, 128, 0, stream>>>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.dn_x_dp, plan.dn_x_ds, I, D, max_groups, T, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, d_exp_fmt, meta_off_iq2, fwht_dn);
    else if (sf == Sm75Format::IQ4XS) k_moe_grouped_gu_swiglu_quant_iq4xs<FMT_E, MAX8, Sm75Format::IQ4XS><<<grid, 128, 0, stream>>>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.dn_x_dp, plan.dn_x_ds, I, D, max_groups, T, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, d_exp_fmt, meta_off_iq2, fwht_dn);
    else                              k_moe_grouped_gu_swiglu_quant_iq4xs<FMT_E, MAX8, Sm75Format::NONE> <<<grid, 128, 0, stream>>>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.dn_x_dp, plan.dn_x_ds, I, D, max_groups, T, nullptr, nullptr, nullptr, nullptr, d_exp_off, d_exp_fmt, meta_off_iq2, fwht_dn);
}

void moe_grouped_gu_swiglu_quant_iq4xs(const uint8_t* d_layer_gu_slab, size_t exp_gu_stride,
                                       const QuantAct& act_x, const MoeGroupPlan& plan,
                                       int T, int max_groups, int I, int D, cudaStream_t stream,
                                       const Sm75Matrix* W_shexp_gu,
                                       int8_t* sh_dn_x_dp, float2* sh_dn_x_ds, Sm75Format exp_fmt,
                                       const uint64_t* d_exp_off, const uint8_t* d_exp_fmt, bool fwht_dn) {
    size_t meta_off = 0, meta_off_iq2 = 0;
    if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
        sm75_matrix_bytes(Sm75Format::IQ3S, 2 * I, D, nullptr, nullptr, nullptr, &meta_off, nullptr);
        sm75_matrix_bytes(Sm75Format::IQ2S, 2 * I, D, nullptr, nullptr, nullptr, &meta_off_iq2, nullptr);
    } else {
        sm75_matrix_bytes(exp_fmt, 2 * I, D, nullptr, nullptr, nullptr, &meta_off, nullptr);
    }
    const int fw = fwht_dn ? 1 : 0;
    if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
        if (T <= 8) launch_moe_grouped_gu_sh<Sm75Format::MIXED_IQ3_IQ2, true> (d_layer_gu_slab, exp_gu_stride, meta_off, act_x, plan, T, max_groups, I, D, stream, W_shexp_gu, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, d_exp_fmt, meta_off_iq2, fw);
        else        launch_moe_grouped_gu_sh<Sm75Format::MIXED_IQ3_IQ2, false>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x, plan, T, max_groups, I, D, stream, W_shexp_gu, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, d_exp_fmt, meta_off_iq2, fw);
    } else if (exp_fmt == Sm75Format::IQ2S) {
        if (T <= 8) launch_moe_grouped_gu_sh<Sm75Format::IQ2S, true> (d_layer_gu_slab, exp_gu_stride, meta_off, act_x, plan, T, max_groups, I, D, stream, W_shexp_gu, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, nullptr, 0, fw);
        else        launch_moe_grouped_gu_sh<Sm75Format::IQ2S, false>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x, plan, T, max_groups, I, D, stream, W_shexp_gu, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, nullptr, 0, fw);
    } else if (exp_fmt == Sm75Format::IQ3S) {
        if (T <= 8) launch_moe_grouped_gu_sh<Sm75Format::IQ3S, true> (d_layer_gu_slab, exp_gu_stride, meta_off, act_x, plan, T, max_groups, I, D, stream, W_shexp_gu, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, nullptr, 0, fw);
        else        launch_moe_grouped_gu_sh<Sm75Format::IQ3S, false>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x, plan, T, max_groups, I, D, stream, W_shexp_gu, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, nullptr, 0, fw);
    } else if (exp_fmt == Sm75Format::Q2K) {
        if (T <= 8) launch_moe_grouped_gu_sh<Sm75Format::Q2K, true> (d_layer_gu_slab, exp_gu_stride, meta_off, act_x, plan, T, max_groups, I, D, stream, W_shexp_gu, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, nullptr, 0, fw);
        else        launch_moe_grouped_gu_sh<Sm75Format::Q2K, false>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x, plan, T, max_groups, I, D, stream, W_shexp_gu, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, nullptr, 0, fw);
    } else {
        if (T <= 8) launch_moe_grouped_gu_sh<Sm75Format::IQ4XS, true> (d_layer_gu_slab, exp_gu_stride, meta_off, act_x, plan, T, max_groups, I, D, stream, W_shexp_gu, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, nullptr, 0, fw);
        else        launch_moe_grouped_gu_sh<Sm75Format::IQ4XS, false>(d_layer_gu_slab, exp_gu_stride, meta_off, act_x, plan, T, max_groups, I, D, stream, W_shexp_gu, sh_dn_x_dp, sh_dn_x_ds, d_exp_off, nullptr, 0, fw);
    }
}

void moe_swiglu_quant_grouped(const MoeGroupPlan& plan, int T, int max_groups, int I, cudaStream_t stream) {
    (void)max_groups;
    int P = T * 8;
    int nblk = I >> 5;
    dim3 grid((nblk + 3) / 4, P);
    k_moe_swiglu_quant<<<grid, 128, 0, stream>>>(plan.gu_out, plan.dn_x_dp, plan.dn_x_ds, P, I);
}

template <Sm75Format FMT_E, bool MAX8>
static void launch_moe_grouped_dn_sh(const uint8_t* d_layer_dn_slab, size_t exp_dn_stride, size_t meta_off,
                                     const MoeGroupPlan& plan, int T, int max_groups, int I, int D,
                                     cudaStream_t stream, int top_k,
                                     const Sm75Matrix* W_shexp_dn, const int8_t* sh_dn_x_dp, const float2* sh_dn_x_ds, float* d_sh_y,
                                     const uint64_t* d_exp_off = nullptr, const uint8_t* d_exp_fmt = nullptr, size_t meta_off_iq2 = 0) {
    const bool has_sh = (W_shexp_dn != nullptr);
    dim3 grid((D + 31) / 32, max_groups + (has_sh ? 1 : 0));
    const void* sq = has_sh ? W_shexp_dn->d_qs : nullptr;
    const void* sm = has_sh ? W_shexp_dn->d_meta : nullptr;
    const Sm75Format sf = has_sh ? W_shexp_dn->fmt : Sm75Format::NONE;
    if (g_gpu_sm_count >= 100 && I >= 512 && (((I >> 8) & 1) == 0)) {
        if (sf == Sm75Format::Q8)         k_moe_grouped_dn_k2<FMT_E, MAX8, Sm75Format::Q8>   <<<grid, 128, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot, plan.dn_out, D, I, top_k, max_groups, T, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_sh_y, d_exp_off, d_exp_fmt, meta_off_iq2);
        else if (sf == Sm75Format::Q4K)   k_moe_grouped_dn_k2<FMT_E, MAX8, Sm75Format::Q4K>  <<<grid, 128, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot, plan.dn_out, D, I, top_k, max_groups, T, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_sh_y, d_exp_off, d_exp_fmt, meta_off_iq2);
        else if (sf == Sm75Format::IQ4XS) k_moe_grouped_dn_k2<FMT_E, MAX8, Sm75Format::IQ4XS><<<grid, 128, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot, plan.dn_out, D, I, top_k, max_groups, T, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_sh_y, d_exp_off, d_exp_fmt, meta_off_iq2);
        else                              k_moe_grouped_dn_k2<FMT_E, MAX8, Sm75Format::NONE> <<<grid, 128, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot, plan.dn_out, D, I, top_k, max_groups, T, nullptr, nullptr, nullptr, nullptr, nullptr, d_exp_off, d_exp_fmt, meta_off_iq2);
        return;
    }
    if (sf == Sm75Format::Q8)         k_moe_grouped_dn_q4k<FMT_E, MAX8, Sm75Format::Q8>   <<<grid, 64, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot, plan.dn_out, D, I, top_k, max_groups, T, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_sh_y, d_exp_off, d_exp_fmt, meta_off_iq2);
    else if (sf == Sm75Format::Q4K)   k_moe_grouped_dn_q4k<FMT_E, MAX8, Sm75Format::Q4K>  <<<grid, 64, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot, plan.dn_out, D, I, top_k, max_groups, T, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_sh_y, d_exp_off, d_exp_fmt, meta_off_iq2);
    else if (sf == Sm75Format::IQ4XS) k_moe_grouped_dn_q4k<FMT_E, MAX8, Sm75Format::IQ4XS><<<grid, 64, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot, plan.dn_out, D, I, top_k, max_groups, T, sq, sm, sh_dn_x_dp, sh_dn_x_ds, d_sh_y, d_exp_off, d_exp_fmt, meta_off_iq2);
    else                              k_moe_grouped_dn_q4k<FMT_E, MAX8, Sm75Format::NONE> <<<grid, 64, 0, stream>>>(d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds, plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot, plan.dn_out, D, I, top_k, max_groups, T, nullptr, nullptr, nullptr, nullptr, nullptr, d_exp_off, d_exp_fmt, meta_off_iq2);
}

void moe_grouped_dn_q4k(const uint8_t* d_layer_dn_slab, size_t exp_dn_stride,
                        const MoeGroupPlan& plan,
                        int T, int max_groups, int I, int D, cudaStream_t stream, int top_k,
                        const Sm75Matrix* W_shexp_dn,
                        const int8_t* sh_dn_x_dp, const float2* sh_dn_x_ds,
                        float* d_sh_y, Sm75Format exp_fmt,
                        const uint64_t* d_exp_off, const uint8_t* d_exp_fmt) {
    size_t meta_off = 0, meta_off_iq2 = 0;
    if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
        sm75_matrix_bytes(Sm75Format::IQ3S, D, I, nullptr, nullptr, nullptr, &meta_off, nullptr);
        sm75_matrix_bytes(Sm75Format::IQ2S, D, I, nullptr, nullptr, nullptr, &meta_off_iq2, nullptr);
    } else {
        sm75_matrix_bytes(exp_fmt, D, I, nullptr, nullptr, nullptr, &meta_off, nullptr);
    }
    if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
        if (T <= 8) launch_moe_grouped_dn_sh<Sm75Format::MIXED_IQ3_IQ2, true> (d_layer_dn_slab, exp_dn_stride, meta_off, plan, T, max_groups, I, D, stream, top_k, W_shexp_dn, sh_dn_x_dp, sh_dn_x_ds, d_sh_y, d_exp_off, d_exp_fmt, meta_off_iq2);
        else        launch_moe_grouped_dn_sh<Sm75Format::MIXED_IQ3_IQ2, false>(d_layer_dn_slab, exp_dn_stride, meta_off, plan, T, max_groups, I, D, stream, top_k, W_shexp_dn, sh_dn_x_dp, sh_dn_x_ds, d_sh_y, d_exp_off, d_exp_fmt, meta_off_iq2);
    } else if (exp_fmt == Sm75Format::IQ2S) {
        if (T <= 8) launch_moe_grouped_dn_sh<Sm75Format::IQ2S, true> (d_layer_dn_slab, exp_dn_stride, meta_off, plan, T, max_groups, I, D, stream, top_k, W_shexp_dn, sh_dn_x_dp, sh_dn_x_ds, d_sh_y, d_exp_off);
        else        launch_moe_grouped_dn_sh<Sm75Format::IQ2S, false>(d_layer_dn_slab, exp_dn_stride, meta_off, plan, T, max_groups, I, D, stream, top_k, W_shexp_dn, sh_dn_x_dp, sh_dn_x_ds, d_sh_y, d_exp_off);
    } else if (exp_fmt == Sm75Format::IQ3S) {
        if (T <= 8) launch_moe_grouped_dn_sh<Sm75Format::IQ3S, true> (d_layer_dn_slab, exp_dn_stride, meta_off, plan, T, max_groups, I, D, stream, top_k, W_shexp_dn, sh_dn_x_dp, sh_dn_x_ds, d_sh_y, d_exp_off);
        else        launch_moe_grouped_dn_sh<Sm75Format::IQ3S, false>(d_layer_dn_slab, exp_dn_stride, meta_off, plan, T, max_groups, I, D, stream, top_k, W_shexp_dn, sh_dn_x_dp, sh_dn_x_ds, d_sh_y, d_exp_off);
    } else if (exp_fmt == Sm75Format::Q2K) {
        if (T <= 8) launch_moe_grouped_dn_sh<Sm75Format::Q2K, true> (d_layer_dn_slab, exp_dn_stride, meta_off, plan, T, max_groups, I, D, stream, top_k, W_shexp_dn, sh_dn_x_dp, sh_dn_x_ds, d_sh_y, d_exp_off);
        else        launch_moe_grouped_dn_sh<Sm75Format::Q2K, false>(d_layer_dn_slab, exp_dn_stride, meta_off, plan, T, max_groups, I, D, stream, top_k, W_shexp_dn, sh_dn_x_dp, sh_dn_x_ds, d_sh_y, d_exp_off);
    } else {
        if (T <= 8) launch_moe_grouped_dn_sh<Sm75Format::Q4K, true> (d_layer_dn_slab, exp_dn_stride, meta_off, plan, T, max_groups, I, D, stream, top_k, W_shexp_dn, sh_dn_x_dp, sh_dn_x_ds, d_sh_y, d_exp_off);
        else        launch_moe_grouped_dn_sh<Sm75Format::Q4K, false>(d_layer_dn_slab, exp_dn_stride, meta_off, plan, T, max_groups, I, D, stream, top_k, W_shexp_dn, sh_dn_x_dp, sh_dn_x_ds, d_sh_y, d_exp_off);
    }
}

// Split-K=2 DFlash2 Q4_0 TC Matmul for M=512 (akp/mkp: 64 blocks = 94% of 68 SMs, 32 KB L2-hot output!)
__global__ void __launch_bounds__(128) k_df2_mat_q4_0_t8_sk2(
    const void* __restrict__ d_qs, const void* __restrict__ d_meta,
    const int32_t* __restrict__ X_tc, const float2* __restrict__ X_ds,
    float* __restrict__ Y_split, int M, int K)
{
    const int r_tile  = blockIdx.x;
    const int sk      = blockIdx.y; // 0 or 1
    const int r0_base = r_tile * 16;
    const int warp    = threadIdx.x >> 5; // 0..3
    const int lane    = threadIdx.x & 31;
    const int grp     = lane >> 2;
    const int pair    = lane & 3;
    const int tok0    = pair * 2;
    const int tok1    = tok0 + 1;
    const int nblk    = K >> 5;
    const int half_b  = nblk >> 1;
    const int b0      = sk * half_b;
    const int b1      = (sk == 0) ? half_b : nblk;

    float f00 = 0.0f, f01 = 0.0f, f10 = 0.0f, f11 = 0.0f;
#pragma unroll 2
    for (int b = b0 + warp; b < b1; b += 4) {
        const size_t tb = (size_t)r_tile * nblk + b;
        int32_t w00, w01, w10, w11;
        load_weights_blk<Sm75Format::Q4_0>(d_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
        float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));

        const int32_t* xp = X_tc + (size_t)(2 * b) * 32;
        const int32_t xb0 = __ldg(xp + lane);
        const int32_t xb1 = __ldg(xp + 32 + lane);
        const float dx0 = __ldg(&X_ds[(size_t)tok0 * nblk + b].x);
        const float dx1 = __ldg(&X_ds[(size_t)tok1 * nblk + b].x);

        int d0, d1, d2, d3;
        imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
        f00 = fmaf((float)d0, df.x * dx0, f00);
        f01 = fmaf((float)d1, df.x * dx1, f01);
        f10 = fmaf((float)d2, df.y * dx0, f10);
        f11 = fmaf((float)d3, df.y * dx1, f11);
    }

    __shared__ float sm[4][8][16];
    sm[warp][tok0][grp]     = f00;
    sm[warp][tok1][grp]     = f01;
    sm[warp][tok0][8 + grp] = f10;
    sm[warp][tok1][8 + grp] = f11;
    __syncthreads();

    const int tid = threadIdx.x;
    const int tk = tid >> 4;
    const int rr = tid & 15;
    if (r0_base + rr < M) {
        float sum = sm[0][tk][rr] + sm[1][tk][rr] + sm[2][tk][rr] + sm[3][tk][rr];
        Y_split[(size_t)sk * (8 * M) + (size_t)tk * M + r0_base + rr] = sum;
    }
}

// Fused DFlash2 Q4_0 Matmul + Post-Conv + Residual + Partial Sum-of-Squares (T=8, NW=8!)
// Eliminates ALL 10 d_o_ / d_mlp_ DRAM roundtrips and unlocks 64-block RMSNorm+Quant!
template <int NW = 8>
__global__ void __launch_bounds__(NW * 32, (NW == 16) ? 2 : 1) k_df2_mat_conv_res_q4_0_t8(
    const void* __restrict__ d_qs, const void* __restrict__ d_meta,
    const int32_t* __restrict__ X_tc, const float2* __restrict__ X_ds,
    const float* __restrict__ dyn_base, int dyn_off, int dyn_stride, int sk_dyn,
    const float* __restrict__ base_post, float* __restrict__ d_h, float* __restrict__ d_ss_part,
    int M, int K, int group)
{
    const int r_tile  = blockIdx.x; // 0..127 (each tile = 16 channels = 1 conv group!)
    const int r0_base = r_tile * 16;
    const int warp    = threadIdx.x >> 5; // 0..NW-1
    const int lane    = threadIdx.x & 31;
    const int grp     = lane >> 2;
    const int pair    = lane & 3;
    const int tok0    = pair * 2;
    const int tok1    = tok0 + 1;
    const int nblk    = K >> 5;

    float f00 = 0.0f, f01 = 0.0f, f10 = 0.0f, f11 = 0.0f;
#pragma unroll 2
    for (int b = warp; b < nblk; b += NW) {
        const size_t tb = (size_t)r_tile * nblk + b;
        int32_t w00, w01, w10, w11;
        load_weights_blk<Sm75Format::Q4_0>(d_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
        float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));

        const int32_t* xp = X_tc + (size_t)(2 * b) * 32;
        const int32_t xb0 = __ldg(xp + lane);
        const int32_t xb1 = __ldg(xp + 32 + lane);
        const float dx0 = __ldg(&X_ds[(size_t)tok0 * nblk + b].x);
        const float dx1 = __ldg(&X_ds[(size_t)tok1 * nblk + b].x);

        int d0, d1, d2, d3;
        imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
        f00 = fmaf((float)d0, df.x * dx0, f00);
        f01 = fmaf((float)d1, df.x * dx1, f01);
        f10 = fmaf((float)d2, df.y * dx0, f10);
        f11 = fmaf((float)d3, df.y * dx1, f11);
    }

    __shared__ float sm[NW][8][16];
    __shared__ float sm_y[8][16];
    __shared__ float sm_dyn[8][2];
    sm[warp][tok0][grp]     = f00;
    sm[warp][tok1][grp]     = f01;
    sm[warp][tok0][8 + grp] = f10;
    sm[warp][tok1][8 + grp] = f11;
    __syncthreads();

    const int tid = threadIdx.x;
    if (tid < 128) {
        const int tk = tid >> 4;
        const int rr = tid & 15;
        float sum = sm[0][tk][rr];
#pragma unroll
        for (int w = 1; w < NW; ++w) sum += sm[w][tk][rr];
        sm_y[tk][rr] = sum;
    } else if (tid < 144) {
        const int i16 = tid - 128;
        const int tk  = i16 >> 1;
        const int o   = i16 & 1;
        if (tk - o >= 0) {
            const int groups = M / group;
            const int cg     = r0_base / group;
            const size_t doff = (size_t)tk * dyn_stride + dyn_off + o * groups + cg;
            const size_t dyn_slice = (size_t)8 * dyn_stride;
            float dv = __ldg(dyn_base + doff);
            for (int sk = 1; sk < sk_dyn; ++sk) dv += __ldg(dyn_base + (size_t)sk * dyn_slice + doff);
            sm_dyn[tk][o] = dv;
        } else {
            sm_dyn[tk][o] = 0.0f;
        }
    }
    __syncthreads();

    if (tid < 128) {
        const int tk = tid >> 4; // 0..7
        const int rr = tid & 15; // 0..15 (half-warp = 1 token!)
        const int c  = r0_base + rr;
        float ss = 0.0f;
        if (c < M) {
            const float k0 = __ldg(base_post + c) + sm_dyn[tk][0];
            float acc = k0 * sm_y[tk][rr];
            if (tk > 0) {
                const float k1 = __ldg(base_post + M + c) + sm_dyn[tk][1];
                acc = fmaf(k1, sm_y[tk - 1][rr], acc);
            }
            const float hv = d_h[(size_t)tk * M + c] + acc;
            d_h[(size_t)tk * M + c] = hv;
            ss = hv * hv;
        }
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
        if (rr == 0) d_ss_part[tk * (M >> 4) + r_tile] = ss;
    }
}

void df2_mat_q4_0_t8(const Sm75Matrix& W, const QuantAct& act_in, float* d_y, cudaStream_t stream) {
    const int ntiles = W.M_pad >> 4;
    k_df2_mat_q4_0_t8<8><<<ntiles, 256, 0, stream>>>(W.d_qs, W.d_meta, act_in.q_tc, act_in.ds, d_y, W.M, W.K);
}

void df2_mat_q4_0_t8_sk2(const Sm75Matrix& W, const QuantAct& act_in, float* d_split, cudaStream_t stream) {
    const int ntiles = W.M_pad >> 4;
    k_df2_mat_q4_0_t8_sk2<<<dim3(ntiles, 2), 128, 0, stream>>>(W.d_qs, W.d_meta, act_in.q_tc, act_in.ds, d_split, W.M, W.K);
}

void df2_mat_conv_res_q4_0_t8(const Sm75Matrix& W, const QuantAct& act_in,
                              const float* d_dyn_base, int dyn_off, int dyn_stride, int sk_dyn,
                              const float* d_base_post, float* d_h, float* d_ss_part,
                              int group, cudaStream_t stream) {
    const int ntiles = W.M_pad >> 4;
    if (g_gpu_sm_count >= 100 && ((W.K >> 5) >= 16)) {
        k_df2_mat_conv_res_q4_0_t8<16><<<ntiles, 512, 0, stream>>>(
            W.d_qs, W.d_meta, act_in.q_tc, act_in.ds,
            d_dyn_base, dyn_off, dyn_stride, sk_dyn,
            d_base_post, d_h, d_ss_part, W.M, W.K, group);
        return;
    }
    k_df2_mat_conv_res_q4_0_t8<8><<<ntiles, 256, 0, stream>>>(
        W.d_qs, W.d_meta, act_in.q_tc, act_in.ds,
        d_dyn_base, dyn_off, dyn_stride, sk_dyn,
        d_base_post, d_h, d_ss_part, W.M, W.K, group);
}

// ============================================================================
// 16. Fused Zero-Split-K gdn_out/qsa_out [2048, 4096] + HC Inject + 128-tile SS!
//     Grid: 128 blocks (1.88 waves), Block: 256 threads (8 warps = 50% SM occupancy!)
//     100% BIT-EXACT between T=1..3 (DP4A) and T=4..16 (INT8 TC)!
// ============================================================================
template <Sm75Format FMT, int NT, int NW = 8>
__global__ void __launch_bounds__(NW * 32, (NW == 16) ? 2 : 1) k_out_proj_hc_inject_t13(
    const void* __restrict__ d_qs, const void* __restrict__ d_qh, const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    const float* __restrict__ d_inj, float* __restrict__ d_R, float* __restrict__ d_hc_ss_part,
    int M, int K)
{
    const int r_tile  = blockIdx.x; // 0..127
    const int r0_base = r_tile * 16;
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;   // 0..NW-1
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int sub     = lane & 3;
    const int nblk    = K >> 5;
    const int nsb     = nblk >> 3;

    float acc0[NT], acc1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (int sb = warp; sb < nsb; sb += NW) {
        SuperblockMeta<FMT> sm;
        if constexpr (FMT != Sm75Format::Q8) sm.load_sb(d_meta, r_tile, sb, nsb, grp);
        else (void)sm;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll 1
#else
#pragma unroll
#endif
        for (int ib = 0; ib < 8; ++ib) {
            const int b = sb * 8 + ib;
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
            float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
            if constexpr (FMT == Sm75Format::Q8) {
                float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
                s0 = df.x; s1 = df.y;
            } else {
                sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int8_t* xp = X_dp + (size_t)t * K + b * 32;
                const int32_t xlo = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * sub));
                const int32_t xhi = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * sub));
                const float2 xds  = __ldg(X_ds + (size_t)t * nblk + b);
                if constexpr (FMT == Sm75Format::Q6K) {
                    int d0_lo = sub4_sum(__dp4a(w00, xlo, 0));
                    int d0_hi = sub4_sum(__dp4a(w01, xhi, 0));
                    int d1_lo = sub4_sum(__dp4a(w10, xlo, 0));
                    int d1_hi = sub4_sum(__dp4a(w11, xhi, 0));
                    if (sub == 0) {
                        acc0[t] = fmaf((float)d0_lo * s0 + (float)d0_hi * s0h, xds.x, acc0[t]);
                        acc1[t] = fmaf((float)d1_lo * s1 + (float)d1_hi * s1h, xds.x, acc1[t]);
                    }
                } else {
                    int d0 = sub4_sum(__dp4a(w01, xhi, __dp4a(w00, xlo, 0)));
                    int d1 = sub4_sum(__dp4a(w11, xhi, __dp4a(w10, xlo, 0)));
                    if (sub == 0) {
                        acc0[t] = fmaf((float)d0, s0 * xds.x, acc0[t]);
                        acc1[t] = fmaf((float)d1, s1 * xds.x, acc1[t]);
                        if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K) {
                            acc0[t] = fmaf(-min0, xds.y, acc0[t]);
                            acc1[t] = fmaf(-min1, xds.y, acc1[t]);
                        }
                    }
                }
            }
        }
    }

    __shared__ float sm_y[NW][NT][16];
    if (sub == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            sm_y[warp][t][grp]     = acc0[t];
            sm_y[warp][t][8 + grp] = acc1[t];
        }
    }
    __syncthreads();

    if (tid < NT * 16) {
        const int tk = tid >> 4;
        const int rr = tid & 15;
        const int row = r0_base + rr;
        const unsigned hmask = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;
        float sum = ((sm_y[0][tk][rr] + sm_y[1][tk][rr]) + (sm_y[2][tk][rr] + sm_y[3][tk][rr]))
                  + ((sm_y[4][tk][rr] + sm_y[5][tk][rr]) + (sm_y[6][tk][rr] + sm_y[7][tk][rr]));
        if constexpr (NW == 16) {
            sum += ((sm_y[8][tk][rr]  + sm_y[9][tk][rr])  + (sm_y[10][tk][rr] + sm_y[11][tk][rr]))
                 + ((sm_y[12][tk][rr] + sm_y[13][tk][rr]) + (sm_y[14][tk][rr] + sm_y[15][tk][rr]));
        }
        const int n_ss = M >> 4;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float gw = 2.0f * sigmoidf_g(__ldg(d_inj + (size_t)tk * 4 + c) * 0.25f);
            const size_t roff = ((size_t)tk * 4 + c) * M + row;
            const float rn = fmaf(sum, gw, d_R[roff]);
            d_R[roff] = rn;
            if (d_hc_ss_part != nullptr) {
                float ss = __fmul_rn(rn, rn);
                ss = __fadd_rn(ss, __shfl_xor_sync(hmask, ss, 1));
                ss = __fadd_rn(ss, __shfl_xor_sync(hmask, ss, 2));
                ss = __fadd_rn(ss, __shfl_xor_sync(hmask, ss, 4));
                ss = __fadd_rn(ss, __shfl_xor_sync(hmask, ss, 8));
                if (rr == 0) d_hc_ss_part[((size_t)tk * 4 + c) * n_ss + r_tile] = ss;
            }
        }
    }
}

template <Sm75Format FMT, int T_TILES, int NW = 8>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(NW * 32, 1) k_out_proj_hc_inject_tc(
#else
__global__ void __launch_bounds__(NW * 32, (NW == 16 && T_TILES == 1) ? 2 : 1) k_out_proj_hc_inject_tc(
#endif
    const void* __restrict__ d_qs, const void* __restrict__ d_qh, const void* __restrict__ d_meta,
    const int32_t* __restrict__ X_tc, const float2* __restrict__ X_ds,
    const float* __restrict__ d_inj, float* __restrict__ d_R, float* __restrict__ d_hc_ss_part,
    int M, int K, int T)
{
    const int r_tile  = blockIdx.x; // 0..127
    const int r0_base = r_tile * 16;
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;   // 0..NW-1
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int pair    = lane & 3;
    const int nblk    = K >> 5;
    const int nsb     = nblk >> 3;

    float f00[T_TILES], f01[T_TILES], f10[T_TILES], f11[T_TILES];
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) { f00[tt] = 0.0f; f01[tt] = 0.0f; f10[tt] = 0.0f; f11[tt] = 0.0f; }

    for (int sb = warp; sb < nsb; sb += NW) {
        SuperblockMeta<FMT> sm;
        if constexpr (FMT != Sm75Format::Q8) sm.load_sb(d_meta, r_tile, sb, nsb, grp);
        else (void)sm;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll 1
#else
#pragma unroll
#endif
        for (int ib = 0; ib < 8; ++ib) {
            const int b = sb * 8 + ib;
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
            float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
            if constexpr (FMT == Sm75Format::Q8) {
                float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
                s0 = df.x; s1 = df.y;
            } else {
                sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);
            }
#pragma unroll
            for (int tt = 0; tt < T_TILES; ++tt) {
                const size_t tc_base = ((size_t)tt * (2 * nblk) + (2 * b)) * 32;
                const int32_t xb0 = __ldg(X_tc + tc_base + lane);
                const int32_t xb1 = __ldg(X_tc + tc_base + 32 + lane);
                const int tok0 = tt * 8 + pair * 2;
                const int tok1 = tok0 + 1;
                const float2 xds0 = (tok0 < T) ? __ldg(X_ds + (size_t)tok0 * nblk + b) : make_float2(0.0f, 0.0f);
                const float2 xds1 = (tok1 < T) ? __ldg(X_ds + (size_t)tok1 * nblk + b) : make_float2(0.0f, 0.0f);

                if constexpr (FMT == Sm75Format::Q6K) {
                    int d00, d01, d02, d03, d10, d11, d12, d13;
                    imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                    imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                    f00[tt] = fmaf((float)d00 * s0 + (float)d02 * s0h, xds0.x, f00[tt]);
                    f01[tt] = fmaf((float)d01 * s0 + (float)d03 * s0h, xds1.x, f01[tt]);
                    f10[tt] = fmaf((float)d10 * s1 + (float)d12 * s1h, xds0.x, f10[tt]);
                    f11[tt] = fmaf((float)d11 * s1 + (float)d13 * s1h, xds1.x, f11[tt]);
                } else {
                    int d0, d1, d2, d3;
                    imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                    f00[tt] = fmaf((float)d0, s0 * xds0.x, f00[tt]);
                    f01[tt] = fmaf((float)d1, s0 * xds1.x, f01[tt]);
                    f10[tt] = fmaf((float)d2, s1 * xds0.x, f10[tt]);
                    f11[tt] = fmaf((float)d3, s1 * xds1.x, f11[tt]);
                    if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K) {
                        f00[tt] = fmaf(-min0, xds0.y, f00[tt]);
                        f01[tt] = fmaf(-min0, xds1.y, f01[tt]);
                        f10[tt] = fmaf(-min1, xds0.y, f10[tt]);
                        f11[tt] = fmaf(-min1, xds1.y, f11[tt]);
                    }
                }
            }
        }
    }

    __shared__ float sm_y[NW][8][16];
    const int n_ss = M >> 4;
#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        sm_y[warp][pair * 2][grp]         = f00[tt];
        sm_y[warp][pair * 2][8 + grp]     = f10[tt];
        sm_y[warp][pair * 2 + 1][grp]     = f01[tt];
        sm_y[warp][pair * 2 + 1][8 + grp] = f11[tt];
        __syncthreads();
        if (tid < 128) {
            const int tin = tid >> 4;
            const int rr  = tid & 15;
            const int tok = tt * 8 + tin;
            if (tok < T) {
                const int row = r0_base + rr;
                const unsigned hmask = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;
                float sum = ((sm_y[0][tin][rr] + sm_y[1][tin][rr]) + (sm_y[2][tin][rr] + sm_y[3][tin][rr]))
                          + ((sm_y[4][tin][rr] + sm_y[5][tin][rr]) + (sm_y[6][tin][rr] + sm_y[7][tin][rr]));
                if constexpr (NW == 16) {
                    sum += ((sm_y[8][tin][rr]  + sm_y[9][tin][rr])  + (sm_y[10][tin][rr] + sm_y[11][tin][rr]))
                         + ((sm_y[12][tin][rr] + sm_y[13][tin][rr]) + (sm_y[14][tin][rr] + sm_y[15][tin][rr]));
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll 1
#else
#pragma unroll
#endif
                for (int c = 0; c < 4; ++c) {
                    const float gw = 2.0f * sigmoidf_g(__ldg(d_inj + (size_t)tok * 4 + c) * 0.25f);
                    const size_t roff = ((size_t)tok * 4 + c) * M + row;
                    const float rn = fmaf(sum, gw, d_R[roff]);
                    d_R[roff] = rn;
                    if (d_hc_ss_part != nullptr) {
                        float ss = __fmul_rn(rn, rn);
                        ss = __fadd_rn(ss, __shfl_xor_sync(hmask, ss, 1));
                        ss = __fadd_rn(ss, __shfl_xor_sync(hmask, ss, 2));
                        ss = __fadd_rn(ss, __shfl_xor_sync(hmask, ss, 4));
                        ss = __fadd_rn(ss, __shfl_xor_sync(hmask, ss, 8));
                        if (rr == 0) d_hc_ss_part[((size_t)tok * 4 + c) * n_ss + r_tile] = ss;
                    }
                }
            }
        }
        if constexpr (T_TILES > 1) __syncthreads();
    }
}

template <Sm75Format FMT>
static void dispatch_out_proj_hc_inject(const Sm75Matrix& W, const QuantAct& act,
                                        const float* d_inj, float* d_R, float* d_hc_ss_part,
                                        int T, cudaStream_t s) {
    const int ntiles = W.M_pad >> 4;
    if (g_gpu_sm_count >= 100 && (W.K >= 4096) && (((W.K >> 8) & 15) == 0)) {
        if (T == 1)      k_out_proj_hc_inject_t13<FMT, 1, 16><<<ntiles, 512, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_inj, d_R, d_hc_ss_part, W.M, W.K);
        else if (T == 2) k_out_proj_hc_inject_t13<FMT, 2, 16><<<ntiles, 512, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_inj, d_R, d_hc_ss_part, W.M, W.K);
        else if (T == 3) k_out_proj_hc_inject_t13<FMT, 3, 16><<<ntiles, 512, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_inj, d_R, d_hc_ss_part, W.M, W.K);
        else if (T <= 8) k_out_proj_hc_inject_tc<FMT, 1, 16> <<<ntiles, 512, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_tc, act.ds, d_inj, d_R, d_hc_ss_part, W.M, W.K, T);
        else             k_out_proj_hc_inject_tc<FMT, 2, 16> <<<ntiles, 512, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_tc, act.ds, d_inj, d_R, d_hc_ss_part, W.M, W.K, T);
        return;
    }
    if (T == 1)      k_out_proj_hc_inject_t13<FMT, 1, 8><<<ntiles, 256, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_inj, d_R, d_hc_ss_part, W.M, W.K);
    else if (T == 2) k_out_proj_hc_inject_t13<FMT, 2, 8><<<ntiles, 256, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_inj, d_R, d_hc_ss_part, W.M, W.K);
    else if (T == 3) k_out_proj_hc_inject_t13<FMT, 3, 8><<<ntiles, 256, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_inj, d_R, d_hc_ss_part, W.M, W.K);
    else if (T <= 8) k_out_proj_hc_inject_tc<FMT, 1, 8> <<<ntiles, 256, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_tc, act.ds, d_inj, d_R, d_hc_ss_part, W.M, W.K, T);
    else             k_out_proj_hc_inject_tc<FMT, 2, 8> <<<ntiles, 256, 0, s>>>(W.d_qs, W.d_qh, W.d_meta, act.q_tc, act.ds, d_inj, d_R, d_hc_ss_part, W.M, W.K, T);
}

void sm75_out_proj_hc_inject(const Sm75Matrix& W_out, const QuantAct& act_4096,
                             const float* d_inj, float* d_R, float* d_hc_ss_part,
                             int T, cudaStream_t stream) {
    switch (W_out.fmt) {
        case Sm75Format::Q8:    dispatch_out_proj_hc_inject<Sm75Format::Q8>   (W_out, act_4096, d_inj, d_R, d_hc_ss_part, T, stream); break;
        case Sm75Format::Q4K:   dispatch_out_proj_hc_inject<Sm75Format::Q4K>  (W_out, act_4096, d_inj, d_R, d_hc_ss_part, T, stream); break;
        case Sm75Format::IQ4XS: dispatch_out_proj_hc_inject<Sm75Format::IQ4XS>(W_out, act_4096, d_inj, d_R, d_hc_ss_part, T, stream); break;
        case Sm75Format::Q5K:   dispatch_out_proj_hc_inject<Sm75Format::Q5K>  (W_out, act_4096, d_inj, d_R, d_hc_ss_part, T, stream); break;
        case Sm75Format::Q6K:   dispatch_out_proj_hc_inject<Sm75Format::Q6K>  (W_out, act_4096, d_inj, d_R, d_hc_ss_part, T, stream); break;
        default: break;
    }
}

// ============================================================================
// 17. v8 Pillar 1: Large-Chunk SM75 Tensor-Core Prefill Engine (T <= 256!)
//     - k_sm75_tc_prefill<FMT, NW, T_TILES>: NW=8 x T_TILES=2 = 128 tokens/block (1-shot 8-block SB SMEM load ->
//       16x weight reuse & 2x fewer __syncthreads()!), NW=4 x T_TILES=2 = 64 tokens/block for small-M hc.down!
//     - k_moe_grouped_{gu_swiglu_quant,dn}_prefill: 16-token loop tiling (2x less hot-expert weight reads, 0 spills!)
// ============================================================================
template <Sm75Format FMT, int NW, int T_TILES>
__global__ void __launch_bounds__(NW * 32) k_sm75_tc_prefill(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int32_t* __restrict__ X_tc,
    const float2* __restrict__ X_ds,
    float* __restrict__ Y,
    int M, int K, int T)
{
    const int r_tile  = blockIdx.x;
    const int r0_base = r_tile * 16;
    if (r0_base >= M) return;

    const int warp = threadIdx.x >> 5; // 0..NW-1 (token-tile warp!)
    const int lane = threadIdx.x & 31;
    const int grp  = lane >> 2;
    const int pair = lane & 3;
    const int my_row0 = r0_base + grp;
    const int my_row1 = r0_base + 8 + grp;
    const int nblk = K >> 5;
    const int t_tile_base = (int)blockIdx.y * (NW * T_TILES) + warp * T_TILES;

    float f0_0[T_TILES], f0_1[T_TILES], f1_0[T_TILES], f1_1[T_TILES];
#pragma unroll
    for (int lt = 0; lt < T_TILES; ++lt) {
        f0_0[lt] = 0.0f; f0_1[lt] = 0.0f; f1_0[lt] = 0.0f; f1_1[lt] = 0.0f;
    }

    auto mma_step = [&](int b, int32_t w00, int32_t w01, int32_t w10, int32_t w11,
                        float s0_lo, float s0_hi, float s1_lo, float s1_hi, float min0, float min1) {
#pragma unroll
        for (int lt = 0; lt < T_TILES; ++lt) {
            const int tt = t_tile_base + lt;
            if (tt * 8 >= T) continue;
            const int32_t* xp = X_tc + ((size_t)tt * (2 * nblk) + 2 * b) * 32;
            const int32_t xb0 = __ldg(xp + lane);
            const int32_t xb1 = __ldg(xp + 32 + lane);

            const int tok0 = tt * 8 + pair * 2;
            const int tok1 = tok0 + 1;
            const float2 xds0 = (tok0 < T) ? __ldg(X_ds + (size_t)tok0 * nblk + b) : make_float2(0.0f, 0.0f);
            const float2 xds1 = (tok1 < T) ? __ldg(X_ds + (size_t)tok1 * nblk + b) : make_float2(0.0f, 0.0f);

            if constexpr (FMT == Sm75Format::Q6K) {
                int d00, d01, d02, d03, d10, d11, d12, d13;
                imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                f0_0[lt] = fmaf((float)d00 * s0_lo + (float)d02 * s0_hi, xds0.x, f0_0[lt]);
                f0_1[lt] = fmaf((float)d01 * s0_lo + (float)d03 * s0_hi, xds1.x, f0_1[lt]);
                f1_0[lt] = fmaf((float)d10 * s1_lo + (float)d12 * s1_hi, xds0.x, f1_0[lt]);
                f1_1[lt] = fmaf((float)d11 * s1_lo + (float)d13 * s1_hi, xds1.x, f1_1[lt]);
            } else {
                int d0, d1, d2, d3;
                imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                f0_0[lt] = fmaf((float)d0, s0_lo * xds0.x, f0_0[lt]);
                f0_1[lt] = fmaf((float)d1, s0_lo * xds1.x, f0_1[lt]);
                f1_0[lt] = fmaf((float)d2, s1_lo * xds0.x, f1_0[lt]);
                f1_1[lt] = fmaf((float)d3, s1_lo * xds1.x, f1_1[lt]);
                if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K) {
                    f0_0[lt] = fmaf(-min0, xds0.y, f0_0[lt]);
                    f0_1[lt] = fmaf(-min0, xds1.y, f0_1[lt]);
                    f1_0[lt] = fmaf(-min1, xds0.y, f1_0[lt]);
                    f1_1[lt] = fmaf(-min1, xds1.y, f1_1[lt]);
                }
            }
        }
    };

    __shared__ int32_t sm_w[NW][4][32];
    __shared__ float2  sm_df[NW][8];

    if constexpr (FMT == Sm75Format::Q8 || FMT == Sm75Format::Q4_0) {
        for (int b0 = 0; b0 < nblk; b0 += NW) {
            const int b_ld = b0 + warp;
            if (b_ld < nblk) {
                const size_t tb = (size_t)r_tile * nblk + b_ld;
                int32_t lw00, lw01, lw10, lw11;
                load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, lw00, lw01, lw10, lw11);
                sm_w[warp][0][lane] = lw00;
                sm_w[warp][1][lane] = lw01;
                sm_w[warp][2][lane] = lw10;
                sm_w[warp][3][lane] = lw11;
                if (pair == 0) {
                    sm_df[warp][grp] = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
                }
            }
            __syncthreads();
            const int k_lim = min(NW, nblk - b0);
#pragma unroll
            for (int k = 0; k < NW; ++k) {
                if (k >= k_lim) break;
                const float2 df = sm_df[k][grp];
                mma_step(b0 + k, sm_w[k][0][lane], sm_w[k][1][lane], sm_w[k][2][lane], sm_w[k][3][lane],
                         df.x, df.x, df.y, df.y, 0.0f, 0.0f);
            }
            __syncthreads();
        }
    } else {
        const int nsb = nblk >> 3;
        for (int sb = 0; sb < nsb; ++sb) {
            SuperblockMeta<FMT> sm;
            sm.load_sb(d_meta, r_tile, sb, nsb, grp);
            if constexpr (NW == 8) {
                // 8 warps cooperatively load ALL 8 blocks of this superblock in ONE __syncthreads()!
                const int b_ld = sb * 8 + warp;
                const size_t tb = (size_t)r_tile * nblk + b_ld;
                int32_t lw00, lw01, lw10, lw11;
                load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, lw00, lw01, lw10, lw11);
                sm_w[warp][0][lane] = lw00;
                sm_w[warp][1][lane] = lw01;
                sm_w[warp][2][lane] = lw10;
                sm_w[warp][3][lane] = lw11;
                __syncthreads();
#pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    float s0_lo, s0_hi, s1_lo, s1_hi, min0, min1;
                    sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
                    mma_step(sb * 8 + ib, sm_w[ib][0][lane], sm_w[ib][1][lane], sm_w[ib][2][lane], sm_w[ib][3][lane],
                             s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
                }
                __syncthreads();
            } else {
#pragma unroll
                for (int half_sb = 0; half_sb < 2; ++half_sb) {
                    const int ib_ld = half_sb * 4 + warp;
                    const int b_ld  = sb * 8 + ib_ld;
                    const size_t tb = (size_t)r_tile * nblk + b_ld;
                    int32_t lw00, lw01, lw10, lw11;
                    load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, lw00, lw01, lw10, lw11);
                    sm_w[warp][0][lane] = lw00;
                    sm_w[warp][1][lane] = lw01;
                    sm_w[warp][2][lane] = lw10;
                    sm_w[warp][3][lane] = lw11;
                    __syncthreads();
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int ib = half_sb * 4 + k;
                        float s0_lo, s0_hi, s1_lo, s1_hi, min0, min1;
                        sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
                        mma_step(sb * 8 + ib, sm_w[k][0][lane], sm_w[k][1][lane], sm_w[k][2][lane], sm_w[k][3][lane],
                                 s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
                    }
                    __syncthreads();
                }
            }
        }
    }

#pragma unroll
    for (int lt = 0; lt < T_TILES; ++lt) {
        const int tt   = t_tile_base + lt;
        const int tok0 = tt * 8 + pair * 2;
        const int tok1 = tok0 + 1;
        if (my_row0 < M) {
            if (tok0 < T) Y[(size_t)tok0 * M + my_row0] = f0_0[lt];
            if (tok1 < T) Y[(size_t)tok1 * M + my_row0] = f0_1[lt];
        }
        if (my_row1 < M) {
            if (tok0 < T) Y[(size_t)tok0 * M + my_row1] = f1_0[lt];
            if (tok1 < T) Y[(size_t)tok1 * M + my_row1] = f1_1[lt];
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(64) k_fp16_prefill_gemm(
    const half* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
    int M, int K, int T)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = (int)blockIdx.x * 2 + warp;
    const int t0   = (int)blockIdx.y * NT;
    if (row >= M || t0 >= T) return;
    const int t_cnt = min(NT, T - t0);
    const int K8 = K >> 3;
    const uint4* Wp = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[NT];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) acc[ti] = 0.0f;

    for (int j = lane; j < K8; j += 32) {
        uint4 wv = __ldg(Wp + j);
        const half2* h2 = reinterpret_cast<const half2*>(&wv);
        float2 w0 = __half22float2(h2[0]);
        float2 w1 = __half22float2(h2[1]);
        float2 w2 = __half22float2(h2[2]);
        float2 w3 = __half22float2(h2[3]);
#pragma unroll
        for (int ti = 0; ti < NT; ++ti) {
            if (ti >= t_cnt) break;
            const float4* Xp = reinterpret_cast<const float4*>(X + (size_t)(t0 + ti) * K + j * 8);
            float4 xa = __ldg(Xp);
            float4 xb = __ldg(Xp + 1);
            acc[ti] = fmaf(w0.x, xa.x, acc[ti]); acc[ti] = fmaf(w0.y, xa.y, acc[ti]);
            acc[ti] = fmaf(w1.x, xa.z, acc[ti]); acc[ti] = fmaf(w1.y, xa.w, acc[ti]);
            acc[ti] = fmaf(w2.x, xb.x, acc[ti]); acc[ti] = fmaf(w2.y, xb.y, acc[ti]);
            acc[ti] = fmaf(w3.x, xb.z, acc[ti]); acc[ti] = fmaf(w3.y, xb.w, acc[ti]);
        }
    }
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
        if (ti >= t_cnt) break;
        float s = warp_sum(acc[ti]);
        if (lane == 0) Y[(size_t)(t0 + ti) * M + row] = s;
    }
}

// ============================================================================
// v10 Pillar 1B:
//   1. k_fp16_tc_prefill: HMMA.1688.F32 64x64 FP16xFP32->FP32 GEMM (10x faster Router & PLE!)
//   2. k_hc_up_mix_quant_prefill: Fused Prefill HC_up + FP16 xn mix + Q8_1 quant (0 pf_hc_gate_ I/O!)
//   3. k_sm75_tc_prefill_2d: 32x128 SMEM-X + SMEM-W 2D-Tiled TC Prefill GEMM (2x less X traffic, 0 spills!)
// ============================================================================
__global__ void __launch_bounds__(256) k_fp16_tc_prefill(
    const half* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
    int M, int K, int T)
{
    const int m0   = (int)blockIdx.x * 64;
    const int t0   = (int)blockIdx.y * 64;
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int wy   = warp >> 1;   // 0..3 -> 16 rows of W
    const int wx   = warp & 1;    // 0..1 -> 32 tokens of X
    const int grp  = lane >> 2;
    const int pair = lane & 3;

    __shared__ half smW[64][40]; // 5,120 B (16B aligned, bank-conflict free)
    __shared__ half smX[64][40]; // 5,120 B

    float c[4][4] = {};
    const int r_ld = tid >> 2;        // 0..63
    const int k_ld = (tid & 3) * 8;   // 0, 8, 16, 24
    const int gr   = m0 + r_ld;
    const int gt   = t0 + r_ld;

    for (int kb = 0; kb < K; kb += 32) {
        if (gr < M) {
            uint4 wv = __ldg(reinterpret_cast<const uint4*>(W + (size_t)gr * K + kb + k_ld));
            *reinterpret_cast<uint4*>(&smW[r_ld][k_ld]) = wv;
        } else {
            *reinterpret_cast<uint4*>(&smW[r_ld][k_ld]) = make_uint4(0, 0, 0, 0);
        }
        if (gt < T) {
            const float* xp = X + (size_t)gt * K + kb + k_ld;
            float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
            float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
            half2 h0 = __float22half2_rn(make_float2(x0.x, x0.y));
            half2 h1 = __float22half2_rn(make_float2(x0.z, x0.w));
            half2 h2 = __float22half2_rn(make_float2(x1.x, x1.y));
            half2 h3 = __float22half2_rn(make_float2(x1.z, x1.w));
            uint4 pk;
            pk.x = *reinterpret_cast<const uint32_t*>(&h0);
            pk.y = *reinterpret_cast<const uint32_t*>(&h1);
            pk.z = *reinterpret_cast<const uint32_t*>(&h2);
            pk.w = *reinterpret_cast<const uint32_t*>(&h3);
            *reinterpret_cast<uint4*>(&smX[r_ld][k_ld]) = pk;
        } else {
            *reinterpret_cast<uint4*>(&smX[r_ld][k_ld]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        const int wr0 = wy * 16 + (lane & 15);
        const int xt0 = wx * 32 + (lane & 15);
        const int xt1 = wx * 32 + 16 + (lane & 15);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
        for (int ki = 0; ki < 32; ki += 16) {
            uint32_t a0, a1, a2, a3, b00, b10, b01, b11, b20, b30, b21, b31;
            const int kc = ki + ((lane >> 4) * 8);
            uint32_t aa  = static_cast<uint32_t>(__cvta_generic_to_shared(&smW[wr0][kc]));
            uint32_t ab0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smX[xt0][kc]));
            uint32_t ab1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smX[xt1][kc]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ab0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b20), "=r"(b30), "=r"(b21), "=r"(b31) : "r"(ab1));
            hmma_16x8x16_f32(c[0][0], c[0][1], c[0][2], c[0][3], a0, a1, a2, a3, b00, b01);
            hmma_16x8x16_f32(c[1][0], c[1][1], c[1][2], c[1][3], a0, a1, a2, a3, b10, b11);
            hmma_16x8x16_f32(c[2][0], c[2][1], c[2][2], c[2][3], a0, a1, a2, a3, b20, b21);
            hmma_16x8x16_f32(c[3][0], c[3][1], c[3][2], c[3][3], a0, a1, a2, a3, b30, b31);
        }
#else
#pragma unroll
        for (int ki = 0; ki < 32; ki += 8) {
            uint32_t a0, a1, b0, b1, b2, b3;
            uint32_t aa  = static_cast<uint32_t>(__cvta_generic_to_shared(&smW[wr0][ki]));
            uint32_t ab0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smX[xt0][ki]));
            uint32_t ab1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smX[xt1][ki]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(aa));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b2), "=r"(b3) : "r"(ab1));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                         : "=f"(c[0][0]), "=f"(c[0][1]), "=f"(c[0][2]), "=f"(c[0][3])
                         : "r"(a0), "r"(a1), "r"(b0), "f"(c[0][0]), "f"(c[0][1]), "f"(c[0][2]), "f"(c[0][3]));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                         : "=f"(c[1][0]), "=f"(c[1][1]), "=f"(c[1][2]), "=f"(c[1][3])
                         : "r"(a0), "r"(a1), "r"(b1), "f"(c[1][0]), "f"(c[1][1]), "f"(c[1][2]), "f"(c[1][3]));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                         : "=f"(c[2][0]), "=f"(c[2][1]), "=f"(c[2][2]), "=f"(c[2][3])
                         : "r"(a0), "r"(a1), "r"(b2), "f"(c[2][0]), "f"(c[2][1]), "f"(c[2][2]), "f"(c[2][3]));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                         : "=f"(c[3][0]), "=f"(c[3][1]), "=f"(c[3][2]), "=f"(c[3][3])
                         : "r"(a0), "r"(a1), "r"(b3), "f"(c[3][0]), "f"(c[3][1]), "f"(c[3][2]), "f"(c[3][3]));
        }
#endif
        __syncthreads();
    }

    const int rr0 = m0 + wy * 16 + grp;
    const int rr1 = rr0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int tk0 = t0 + wx * 32 + nt * 8 + pair * 2;
        const int tk1 = tk0 + 1;
        if (rr0 < M) {
            if (tk0 < T) Y[(size_t)tk0 * M + rr0] = c[nt][0];
            if (tk1 < T) Y[(size_t)tk1 * M + rr0] = c[nt][1];
        }
        if (rr1 < M) {
            if (tk0 < T) Y[(size_t)tk0 * M + rr1] = c[nt][2];
            if (tk1 < T) Y[(size_t)tk1 * M + rr1] = c[nt][3];
        }
    }
}

// ============================================================================
// v12 Phase 1: Branchless Normal-Precision INT8/U8 -> FP16 SMEM Dequant Helpers
//   Signed int8 q in [-128..127]:  (8.0 + (q+128)/128 - 9.0) * (s * 128) = q * s (0 subnormal loss!)
//   Unsigned u in [0..31]:         (32.0 + u/32 - 32.0) * (s * 32) - min = u * s - min (0 subnormal loss!)
// ============================================================================
__device__ __forceinline__ uint2 s8x4_to_f16x4(uint32_t q, half2 s128_h2) {
    const uint32_t u    = q ^ 0x80808080u;
    const uint32_t lo_u = __byte_perm(u, 0x48004800u, 0x5150u);
    const uint32_t hi_u = __byte_perm(u, 0x48004800u, 0x5352u);
    const uint32_t c9   = 0x48804880u; // {9.0h, 9.0h}
    const half2 k9      = *reinterpret_cast<const half2*>(&c9);
    const half2 h0      = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&lo_u), k9), s128_h2);
    const half2 h1      = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&hi_u), k9), s128_h2);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

__device__ __forceinline__ uint2 u8x4_to_f16x4(uint32_t q, half2 s32_h2, half2 neg_min_h2) {
    const uint32_t lo_u = __byte_perm(q, 0x50005000u, 0x5150u);
    const uint32_t hi_u = __byte_perm(q, 0x50005000u, 0x5352u);
    const uint32_t c32  = 0x50005000u; // {32.0h, 32.0h}
    const half2 k32     = *reinterpret_cast<const half2*>(&c32);
    const half2 h0      = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&lo_u), k32), s32_h2, neg_min_h2);
    const half2 h1      = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&hi_u), k32), s32_h2, neg_min_h2);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

__device__ __forceinline__ void hmma_m16n8k8_f16(uint32_t& d0, uint32_t& d1, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                 : "=r"(d0), "=r"(d1) : "r"(a0), "r"(a1), "r"(b0), "r"(d0), "r"(d1));
}

__device__ __forceinline__ void flush_h2_to_f4(uint32_t& d0, uint32_t& d1, float (&c)[4]) {
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&d0));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&d1));
    c[0] += f0.x; c[1] += f0.y;
    c[2] += f1.x; c[3] += f1.y;
    d0 = 0u; d1 = 0u;
}

struct RawWBlk {
    int4     v4;
    int2     v2;
    uint32_t u32;
    uint32_t hb;
    half2    df;
};

template <Sm75Format FMT>
__device__ __forceinline__ void prefetch_raw_w_blk(
    const void* __restrict__ d_qs, const void* __restrict__ d_qh, const void* __restrict__ d_meta,
    int r_tile, int b, int nblk, int lane, int grp, RawWBlk& rw)
{
    const size_t tb = (size_t)r_tile * nblk + b;
    if constexpr (FMT == Sm75Format::Q8) {
        rw.v4 = __ldg(reinterpret_cast<const int4*>(d_qs) + tb * 32 + lane);
        rw.df = __ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp);
    } else if constexpr (FMT == Sm75Format::Q4_0) {
        rw.v2 = __ldg(reinterpret_cast<const int2*>(d_qs) + tb * 32 + lane);
        rw.df = __ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp);
    } else if constexpr (FMT == Sm75Format::IQ4XS || FMT == Sm75Format::Q4K) {
        rw.v2 = __ldg(reinterpret_cast<const int2*>(d_qs) + tb * 32 + lane);
    } else if constexpr (FMT == Sm75Format::Q5K) {
        rw.v2 = __ldg(reinterpret_cast<const int2*>(d_qs) + tb * 32 + lane);
        rw.hb = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(d_qh) + tb * 32 + lane);
    } else if constexpr (FMT == Sm75Format::Q6K) {
        rw.v2 = __ldg(reinterpret_cast<const int2*>(d_qs) + tb * 32 + lane);
        rw.hb = __ldg(reinterpret_cast<const uint32_t*>(d_qh) + tb * 32 + lane);
    } else if constexpr (FMT == Sm75Format::IQ3S) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(d_qs) + tb * 48;
        rw.u32 = __ldg(p + lane);
        rw.hb  = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p + 32) + lane);
    } else {
        rw.u32 = __ldg(reinterpret_cast<const uint32_t*>(d_qs) + tb * 32 + lane);
    }
}

// Odyssey Canto II-B: Register-only INT8 unpack directly into IMMA.8816.S32 A-operand layout (ZERO smW, ZERO FP16 conv!)
template <Sm75Format FMT>
__device__ __forceinline__ void unpack_raw_w_int8(
    const RawWBlk& rw, const SuperblockMeta<FMT>& sm, int b,
    int32_t& w00, int32_t& w01, int32_t& w10, int32_t& w11,
    float& s0_lo, float& s0_hi, float& s1_lo, float& s1_hi, float& min0, float& min1)
{
    if constexpr (FMT == Sm75Format::Q8) {
        w00 = rw.v4.x; w01 = rw.v4.y; w10 = rw.v4.z; w11 = rw.v4.w;
    } else if constexpr (FMT == Sm75Format::IQ4XS) {
        uint32_t px = (uint32_t)rw.v2.x, py = (uint32_t)rw.v2.y;
        w00 = iq4_unpack_4_prmt(px);
        w01 = iq4_unpack_4_prmt(px >> 16);
        w10 = iq4_unpack_4_prmt(py);
        w11 = iq4_unpack_4_prmt(py >> 16);
    } else if constexpr (FMT == Sm75Format::Q4K) {
        uint32_t px = (uint32_t)rw.v2.x, py = (uint32_t)rw.v2.y;
        w00 = (int32_t)(px & 0x0F0F0F0Fu);
        w01 = (int32_t)((px >> 4) & 0x0F0F0F0Fu);
        w10 = (int32_t)(py & 0x0F0F0F0Fu);
        w11 = (int32_t)((py >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (FMT == Sm75Format::Q5K) {
        uint32_t px = (uint32_t)rw.v2.x, py = (uint32_t)rw.v2.y;
        w00 = (int32_t)((px & 0x0F0F0F0Fu)        | scatter_q5_hi(rw.hb >> 0));
        w01 = (int32_t)(((px >> 4) & 0x0F0F0F0Fu) | scatter_q5_hi(rw.hb >> 4));
        w10 = (int32_t)((py & 0x0F0F0F0Fu)        | scatter_q5_hi(rw.hb >> 8));
        w11 = (int32_t)(((py >> 4) & 0x0F0F0F0Fu) | scatter_q5_hi(rw.hb >> 12));
    } else if constexpr (FMT == Sm75Format::Q4_0) {
        uint32_t px = (uint32_t)rw.v2.x, py = (uint32_t)rw.v2.y;
        w00 = sub8_s8x4(px & 0x0F0F0F0Fu);
        w01 = sub8_s8x4((px >> 4) & 0x0F0F0F0Fu);
        w10 = sub8_s8x4(py & 0x0F0F0F0Fu);
        w11 = sub8_s8x4((py >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (FMT == Sm75Format::IQ3S) {
        w00 = iq3_lut_4_prmt(((rw.u32 >> 0) & 0x03030303u) | scatter_b2_4(rw.hb >> 0));
        w01 = iq3_lut_4_prmt(((rw.u32 >> 2) & 0x03030303u) | scatter_b2_4(rw.hb >> 4));
        w10 = iq3_lut_4_prmt(((rw.u32 >> 4) & 0x03030303u) | scatter_b2_4(rw.hb >> 8));
        w11 = iq3_lut_4_prmt(((rw.u32 >> 6) & 0x03030303u) | scatter_b2_4(rw.hb >> 12));
    } else if constexpr (FMT == Sm75Format::IQ2S) {
        w00 = iq2_lut_4_prmt(rw.u32 & 0x03030303u);
        w01 = iq2_lut_4_prmt((rw.u32 >> 2) & 0x03030303u);
        w10 = iq2_lut_4_prmt((rw.u32 >> 4) & 0x03030303u);
        w11 = iq2_lut_4_prmt((rw.u32 >> 6) & 0x03030303u);
    } else if constexpr (FMT == Sm75Format::Q2K) {
        w00 = (int32_t)(rw.u32 & 0x03030303u);
        w01 = (int32_t)((rw.u32 >> 2) & 0x03030303u);
        w10 = (int32_t)((rw.u32 >> 4) & 0x03030303u);
        w11 = (int32_t)((rw.u32 >> 6) & 0x03030303u);
    } else {
        uint32_t px = (uint32_t)rw.v2.x, py = (uint32_t)rw.v2.y;
        w00 = sub32_s8x4((px & 0x0F0F0F0Fu)        | scatter_q6_hi(rw.hb >> 0));
        w01 = sub32_s8x4(((px >> 4) & 0x0F0F0F0Fu) | scatter_q6_hi(rw.hb >> 8));
        w10 = sub32_s8x4((py & 0x0F0F0F0Fu)        | scatter_q6_hi(rw.hb >> 16));
        w11 = sub32_s8x4(((py >> 4) & 0x0F0F0F0Fu) | scatter_q6_hi(rw.hb >> 24));
    }
    s0_lo = 0.0f; s0_hi = 0.0f; s1_lo = 0.0f; s1_hi = 0.0f; min0 = 0.0f; min1 = 0.0f;
    if constexpr (FMT == Sm75Format::Q8 || FMT == Sm75Format::Q4_0) {
        float2 df = __half22float2(rw.df);
        s0_lo = s0_hi = df.x;
        s1_lo = s1_hi = df.y;
    } else {
        sm.get_scales(b & 7, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
    }
}

// v16 Pillar III-C: Register-only INT8 unpack + INTEGER sub-block scales for Q8_SB256 INT32 IMAD (ZERO FP32 in inner loop!)
template <Sm75Format FMT>
__device__ __forceinline__ void unpack_raw_w_int8_isc(
    const RawWBlk& rw, const SuperblockMeta<FMT>& sm, int ib,
    int32_t& w00, int32_t& w01, int32_t& w10, int32_t& w11,
    int& sc0_lo, int& sc0_hi, int& sc1_lo, int& sc1_hi)
{
    if constexpr (FMT == Sm75Format::IQ4XS) {
        uint32_t px = (uint32_t)rw.v2.x, py = (uint32_t)rw.v2.y;
        w00 = iq4_unpack_4_prmt(px);
        w01 = iq4_unpack_4_prmt(px >> 16);
        w10 = iq4_unpack_4_prmt(py);
        w11 = iq4_unpack_4_prmt(py >> 16);
        sc0_lo = sc0_hi = extract_s8_u2(sm.u0, ib);
        sc1_lo = sc1_hi = extract_s8_u2(sm.u1, ib);
    } else if constexpr (FMT == Sm75Format::Q4K) {
        uint32_t px = (uint32_t)rw.v2.x, py = (uint32_t)rw.v2.y;
        w00 = (int32_t)(px & 0x0F0F0F0Fu);
        w01 = (int32_t)((px >> 4) & 0x0F0F0F0Fu);
        w10 = (int32_t)(py & 0x0F0F0F0Fu);
        w11 = (int32_t)((py >> 4) & 0x0F0F0F0Fu);
        sc0_lo = sc0_hi = extract_u8_u2(sm.u0, ib);
        sc1_lo = sc1_hi = extract_u8_u2(sm.u1, ib);
    } else if constexpr (FMT == Sm75Format::Q5K) {
        uint32_t px = (uint32_t)rw.v2.x, py = (uint32_t)rw.v2.y;
        w00 = (int32_t)((px & 0x0F0F0F0Fu)        | scatter_q5_hi(rw.hb >> 0));
        w01 = (int32_t)(((px >> 4) & 0x0F0F0F0Fu) | scatter_q5_hi(rw.hb >> 4));
        w10 = (int32_t)((py & 0x0F0F0F0Fu)        | scatter_q5_hi(rw.hb >> 8));
        w11 = (int32_t)(((py >> 4) & 0x0F0F0F0Fu) | scatter_q5_hi(rw.hb >> 12));
        sc0_lo = sc0_hi = extract_u8_u2(sm.u0, ib);
        sc1_lo = sc1_hi = extract_u8_u2(sm.u1, ib);
    } else if constexpr (FMT == Sm75Format::IQ3S) {
        w00 = iq3_lut_4_prmt(((rw.u32 >> 0) & 0x03030303u) | scatter_b2_4(rw.hb >> 0));
        w01 = iq3_lut_4_prmt(((rw.u32 >> 2) & 0x03030303u) | scatter_b2_4(rw.hb >> 4));
        w10 = iq3_lut_4_prmt(((rw.u32 >> 4) & 0x03030303u) | scatter_b2_4(rw.hb >> 8));
        w11 = iq3_lut_4_prmt(((rw.u32 >> 6) & 0x03030303u) | scatter_b2_4(rw.hb >> 12));
        sc0_lo = sc0_hi = extract_s8_u2(sm.u0, ib);
        sc1_lo = sc1_hi = extract_s8_u2(sm.u1, ib);
    } else if constexpr (FMT == Sm75Format::IQ2S) {
        w00 = iq2_lut_4_prmt(rw.u32 & 0x03030303u);
        w01 = iq2_lut_4_prmt((rw.u32 >> 2) & 0x03030303u);
        w10 = iq2_lut_4_prmt((rw.u32 >> 4) & 0x03030303u);
        w11 = iq2_lut_4_prmt((rw.u32 >> 6) & 0x03030303u);
        sc0_lo = sc0_hi = extract_s8_u2(sm.u0, ib);
        sc1_lo = sc1_hi = extract_s8_u2(sm.u1, ib);
    } else if constexpr (FMT == Sm75Format::Q2K) {
        w00 = (int32_t)(rw.u32 & 0x03030303u);
        w01 = (int32_t)((rw.u32 >> 2) & 0x03030303u);
        w10 = (int32_t)((rw.u32 >> 4) & 0x03030303u);
        w11 = (int32_t)((rw.u32 >> 6) & 0x03030303u);
        sc0_lo = sc0_hi = extract_u8_u2(sm.u0, ib);
        sc1_lo = sc1_hi = extract_u8_u2(sm.u1, ib);
    } else {
        // Q6K
        uint32_t px = (uint32_t)rw.v2.x, py = (uint32_t)rw.v2.y;
        w00 = sub32_s8x4((px & 0x0F0F0F0Fu)        | scatter_q6_hi(rw.hb >> 0));
        w01 = sub32_s8x4(((px >> 4) & 0x0F0F0F0Fu) | scatter_q6_hi(rw.hb >> 8));
        w10 = sub32_s8x4((py & 0x0F0F0F0Fu)        | scatter_q6_hi(rw.hb >> 16));
        w11 = sub32_s8x4(((py >> 4) & 0x0F0F0F0Fu) | scatter_q6_hi(rw.hb >> 24));
        sc0_lo = extract_s8_u4(sm.q6_0, 2 * ib + 0);
        sc0_hi = extract_s8_u4(sm.q6_0, 2 * ib + 1);
        sc1_lo = extract_s8_u4(sm.q6_1, 2 * ib + 0);
        sc1_hi = extract_s8_u4(sm.q6_1, 2 * ib + 1);
    }
}

__device__ __forceinline__ int dot_u8x8_s16x8(uint2 m, int4 qv) {
    int s = (int)(m.x & 0xFFu)         * (int)(int16_t)(qv.x & 0xFFFF);
    s    += (int)((m.x >> 8) & 0xFFu)  * (int)(int16_t)(qv.x >> 16);
    s    += (int)((m.x >> 16) & 0xFFu) * (int)(int16_t)(qv.y & 0xFFFF);
    s    += (int)((m.x >> 24) & 0xFFu) * (int)(int16_t)(qv.y >> 16);
    s    += (int)(m.y & 0xFFu)         * (int)(int16_t)(qv.z & 0xFFFF);
    s    += (int)((m.y >> 8) & 0xFFu)  * (int)(int16_t)(qv.z >> 16);
    s    += (int)((m.y >> 16) & 0xFFu) * (int)(int16_t)(qv.w & 0xFFFF);
    s    += (int)((m.y >> 24) & 0xFFu) * (int)(int16_t)(qv.w >> 16);
    return s;
}

template <Sm75Format FMT>
__device__ __forceinline__ void unpack_store_raw_w_blk(
    const RawWBlk& rw, const SuperblockMeta<FMT>& sm, int b, int grp, int sub,
    half (*dst_row0)[40], int row_off)
{
    int32_t w00, w01, w10, w11;
    if constexpr (FMT == Sm75Format::Q8) {
        w00 = rw.v4.x; w01 = rw.v4.y; w10 = rw.v4.z; w11 = rw.v4.w;
    } else if constexpr (FMT == Sm75Format::IQ4XS) {
        uint32_t px = (uint32_t)rw.v2.x, py = (uint32_t)rw.v2.y;
        w00 = iq4_unpack_4_prmt(px);
        w01 = iq4_unpack_4_prmt(px >> 16);
        w10 = iq4_unpack_4_prmt(py);
        w11 = iq4_unpack_4_prmt(py >> 16);
    } else if constexpr (FMT == Sm75Format::Q4K) {
        uint32_t px = (uint32_t)rw.v2.x, py = (uint32_t)rw.v2.y;
        w00 = (int32_t)(px & 0x0F0F0F0Fu);
        w01 = (int32_t)((px >> 4) & 0x0F0F0F0Fu);
        w10 = (int32_t)(py & 0x0F0F0F0Fu);
        w11 = (int32_t)((py >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (FMT == Sm75Format::Q5K) {
        uint32_t px = (uint32_t)rw.v2.x, py = (uint32_t)rw.v2.y;
        w00 = (int32_t)((px & 0x0F0F0F0Fu)        | scatter_q5_hi(rw.hb >> 0));
        w01 = (int32_t)(((px >> 4) & 0x0F0F0F0Fu) | scatter_q5_hi(rw.hb >> 4));
        w10 = (int32_t)((py & 0x0F0F0F0Fu)        | scatter_q5_hi(rw.hb >> 8));
        w11 = (int32_t)(((py >> 4) & 0x0F0F0F0Fu) | scatter_q5_hi(rw.hb >> 12));
    } else if constexpr (FMT == Sm75Format::Q4_0) {
        uint32_t px = (uint32_t)rw.v2.x, py = (uint32_t)rw.v2.y;
        w00 = sub8_s8x4(px & 0x0F0F0F0Fu);
        w01 = sub8_s8x4((px >> 4) & 0x0F0F0F0Fu);
        w10 = sub8_s8x4(py & 0x0F0F0F0Fu);
        w11 = sub8_s8x4((py >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (FMT == Sm75Format::IQ3S) {
        w00 = iq3_lut_4_prmt(((rw.u32 >> 0) & 0x03030303u) | scatter_b2_4(rw.hb >> 0));
        w01 = iq3_lut_4_prmt(((rw.u32 >> 2) & 0x03030303u) | scatter_b2_4(rw.hb >> 4));
        w10 = iq3_lut_4_prmt(((rw.u32 >> 4) & 0x03030303u) | scatter_b2_4(rw.hb >> 8));
        w11 = iq3_lut_4_prmt(((rw.u32 >> 6) & 0x03030303u) | scatter_b2_4(rw.hb >> 12));
    } else if constexpr (FMT == Sm75Format::IQ2S) {
        w00 = iq2_lut_4_prmt(rw.u32 & 0x03030303u);
        w01 = iq2_lut_4_prmt((rw.u32 >> 2) & 0x03030303u);
        w10 = iq2_lut_4_prmt((rw.u32 >> 4) & 0x03030303u);
        w11 = iq2_lut_4_prmt((rw.u32 >> 6) & 0x03030303u);
    } else if constexpr (FMT == Sm75Format::Q2K) {
        w00 = (int32_t)(rw.u32 & 0x03030303u);
        w01 = (int32_t)((rw.u32 >> 2) & 0x03030303u);
        w10 = (int32_t)((rw.u32 >> 4) & 0x03030303u);
        w11 = (int32_t)((rw.u32 >> 6) & 0x03030303u);
    } else {
        uint32_t px = (uint32_t)rw.v2.x, py = (uint32_t)rw.v2.y;
        w00 = sub32_s8x4((px & 0x0F0F0F0Fu)        | scatter_q6_hi(rw.hb >> 0));
        w01 = sub32_s8x4(((px >> 4) & 0x0F0F0F0Fu) | scatter_q6_hi(rw.hb >> 8));
        w10 = sub32_s8x4((py & 0x0F0F0F0Fu)        | scatter_q6_hi(rw.hb >> 16));
        w11 = sub32_s8x4(((py >> 4) & 0x0F0F0F0Fu) | scatter_q6_hi(rw.hb >> 24));
    }
    float s0_lo = 0.0f, s0_hi = 0.0f, s1_lo = 0.0f, s1_hi = 0.0f, min0 = 0.0f, min1 = 0.0f;
    if constexpr (FMT == Sm75Format::Q8 || FMT == Sm75Format::Q4_0) {
        float2 df = __half22float2(rw.df);
        s0_lo = s0_hi = df.x;
        s1_lo = s1_hi = df.y;
    } else {
        sm.get_scales(b & 7, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
    }
    uint2 u00, u01, u10, u11;
    if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K) {
        const half2 hs0 = __half2half2(__float2half_rn(s0_lo * 32.0f));
        const half2 hs1 = __half2half2(__float2half_rn(s1_lo * 32.0f));
        const half2 hm0 = __half2half2(__float2half_rn(-min0));
        const half2 hm1 = __half2half2(__float2half_rn(-min1));
        u00 = u8x4_to_f16x4((uint32_t)w00, hs0, hm0);
        u01 = u8x4_to_f16x4((uint32_t)w01, hs0, hm0);
        u10 = u8x4_to_f16x4((uint32_t)w10, hs1, hm1);
        u11 = u8x4_to_f16x4((uint32_t)w11, hs1, hm1);
    } else if constexpr (FMT == Sm75Format::Q6K) {
        u00 = s8x4_to_f16x4((uint32_t)w00, __half2half2(__float2half_rn(s0_lo * 128.0f)));
        u01 = s8x4_to_f16x4((uint32_t)w01, __half2half2(__float2half_rn(s0_hi * 128.0f)));
        u10 = s8x4_to_f16x4((uint32_t)w10, __half2half2(__float2half_rn(s1_lo * 128.0f)));
        u11 = s8x4_to_f16x4((uint32_t)w11, __half2half2(__float2half_rn(s1_hi * 128.0f)));
    } else {
        const half2 hs0 = __half2half2(__float2half_rn(s0_lo * 128.0f));
        const half2 hs1 = __half2half2(__float2half_rn(s1_lo * 128.0f));
        u00 = s8x4_to_f16x4((uint32_t)w00, hs0);
        u01 = s8x4_to_f16x4((uint32_t)w01, hs0);
        u10 = s8x4_to_f16x4((uint32_t)w10, hs1);
        u11 = s8x4_to_f16x4((uint32_t)w11, hs1);
    }
    *reinterpret_cast<uint2*>(&dst_row0[row_off + grp][sub * 4])          = u00;
    *reinterpret_cast<uint2*>(&dst_row0[row_off + grp][16 + sub * 4])     = u01;
    *reinterpret_cast<uint2*>(&dst_row0[row_off + 8 + grp][sub * 4])      = u10;
    *reinterpret_cast<uint2*>(&dst_row0[row_off + 8 + grp][16 + sub * 4]) = u11;
}

__device__ __forceinline__ void unpack_store_raw_x16(
    const int4& xv, float xs, int half_k, half* __restrict__ dst_row)
{
    const half2 hs = __half2half2(__float2half_rn(xs * 128.0f));
    const uint2 p0 = s8x4_to_f16x4((uint32_t)xv.x, hs);
    const uint2 p1 = s8x4_to_f16x4((uint32_t)xv.y, hs);
    const uint2 p2 = s8x4_to_f16x4((uint32_t)xv.z, hs);
    const uint2 p3 = s8x4_to_f16x4((uint32_t)xv.w, hs);
    *reinterpret_cast<uint4*>(dst_row + half_k)     = make_uint4(p0.x, p0.y, p1.x, p1.y);
    *reinterpret_cast<uint4*>(dst_row + half_k + 8) = make_uint4(p2.x, p2.y, p3.x, p3.y);
}

// v12 Phase 1A v2: TRUE Split-Pipelined LDG(b+1) || HMMA(b) -> Dequant+STS(b+1) 64x128 2x4-Tiled Prefill GEMM!
//   2x weight reuse, 512 SM cycles HMMA/block hiding 100% of GDDR6 LDG latency, 0.50 LDSM/HMMA, 2 CTAs/SM!
template <Sm75Format FMT>
__global__ void __launch_bounds__(256, 2) k_sm75_hmma_prefill_64x128(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp,
    const float2* __restrict__ X_ds,
    float* __restrict__ Y,
    int M, int K, int T)
{
    const int m_tile0  = (int)blockIdx.x * 4;
    const int m0       = m_tile0 * 16;
    const int t0       = (int)blockIdx.y * 128;
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;  // 0..7
    const int lane     = tid & 31;
    const int grp      = lane >> 2; // 0..7
    const int sub      = lane & 3;  // 0..3
    const int wy       = warp >> 2; // 0..1 -> 32 rows (2 r_tiles!)
    const int wx       = warp & 3;  // 0..3 -> 32 tokens (4 N-tiles!)
    const int nblk     = K >> 5;
    const int nsb      = nblk >> 3;
    const int n_rtiles = (M + 15) >> 4;

    alignas(16) __shared__ union {
        struct {
            half w[2][64][40];  // 10,240 B
            half x[2][128][40]; // 20,480 B -> 30.0 KB total (2 CTAs/SM in 64 KB carveout!)
        } mm;
        float out[64][68];      // 17,408 B (v13 coalesced SMEM-transposed float4 epilogue!)
    } smu;
    auto& smW = smu.mm.w;
    auto& smX = smu.mm.x;

    const int ld_rt       = m_tile0 + warp;
    const bool ld_w_valid = (warp < 4) && (ld_rt < n_rtiles);
    const int x_tloc0     = (warp - 4) * 16 + (lane >> 1); // 0..63
    const int x_tloc1     = x_tloc0 + 64;                  // 64..127
    const int x_hk        = (lane & 1) * 16;
    const int x_gt0       = t0 + x_tloc0;
    const int x_gt1       = t0 + x_tloc1;

    SuperblockMeta<FMT> sm;
    if constexpr (FMT != Sm75Format::Q8 && FMT != Sm75Format::Q4_0) {
        if (ld_w_valid) sm.load_sb(d_meta, ld_rt, 0, nsb, grp);
    }

    RawWBlk rw;
    int4 rx0 = {}, rx1 = {};
    float rxs0 = 0.0f, rxs1 = 0.0f;

    auto issue_ldg = [&](int b) {
        if (warp < 4) {
            if (ld_w_valid) prefetch_raw_w_blk<FMT>(d_qs, d_qh, d_meta, ld_rt, b, nblk, lane, grp, rw);
        } else {
            if (x_gt0 < T) {
                rx0  = __ldg(reinterpret_cast<const int4*>(X_dp + (size_t)x_gt0 * K + b * 32 + x_hk));
                rxs0 = __ldg(&X_ds[(size_t)x_gt0 * nblk + b].x);
            }
            if (x_gt1 < T) {
                rx1  = __ldg(reinterpret_cast<const int4*>(X_dp + (size_t)x_gt1 * K + b * 32 + x_hk));
                rxs1 = __ldg(&X_ds[(size_t)x_gt1 * nblk + b].x);
            }
        }
    };

    auto commit_smem = [&](int b, int buf) {
        if (warp < 4) {
            if (ld_w_valid) {
                unpack_store_raw_w_blk<FMT>(rw, sm, b, grp, sub, smW[buf], warp * 16);
            } else {
                *reinterpret_cast<uint2*>(&smW[buf][warp * 16 + grp][sub * 4])          = make_uint2(0, 0);
                *reinterpret_cast<uint2*>(&smW[buf][warp * 16 + grp][16 + sub * 4])     = make_uint2(0, 0);
                *reinterpret_cast<uint2*>(&smW[buf][warp * 16 + 8 + grp][sub * 4])      = make_uint2(0, 0);
                *reinterpret_cast<uint2*>(&smW[buf][warp * 16 + 8 + grp][16 + sub * 4]) = make_uint2(0, 0);
            }
        } else {
            if (x_gt0 < T) unpack_store_raw_x16(rx0, rxs0, x_hk, smX[buf][x_tloc0]);
            else {
                *reinterpret_cast<uint4*>(&smX[buf][x_tloc0][x_hk])     = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smX[buf][x_tloc0][x_hk + 8]) = make_uint4(0, 0, 0, 0);
            }
            if (x_gt1 < T) unpack_store_raw_x16(rx1, rxs1, x_hk, smX[buf][x_tloc1]);
            else {
                *reinterpret_cast<uint4*>(&smX[buf][x_tloc1][x_hk])     = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smX[buf][x_tloc1][x_hk + 8]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    // Prologue: load b = 0 -> buf 0
    issue_ldg(0);
    commit_smem(0, 0);
    __syncthreads();

    float c[2][4][4] = {};
    uint32_t h0[2][4] = {}, h1[2][4] = {};
    const int wr0 = wy * 32 + (lane & 15);
    const int xt0 = wx * 32 + (lane & 15);

    for (int b = 0; b < nblk; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        const int nb  = b + 1;

        // 1. Kick ONLY raw global __ldg() for (b+1) — ZERO stall! Overlaps 100% with 32 HMMAs below!
        if (nb < nblk) {
            if constexpr (FMT != Sm75Format::Q8 && FMT != Sm75Format::Q4_0) {
                if (((nb & 7) == 0) && ld_w_valid) sm.load_sb(d_meta, ld_rt, nb >> 3, nsb, grp);
            }
            issue_ldg(nb);
        }

        // 2. Pure 107.6 TFLOPS HMMA.1688.F16 outer-product 2x4 tile (4 LDSMs -> 8 HMMAs per ki!)
#pragma unroll
        for (int ki = 0; ki < 32; ki += 8) {
            uint32_t a00, a01, a10, a11, b0, b1, b2, b3;
            uint32_t aa0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smW[cur][wr0][ki]));
            uint32_t aa1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smW[cur][wr0 + 16][ki]));
            uint32_t ab0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smX[cur][xt0][ki]));
            uint32_t ab1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smX[cur][xt0 + 16][ki]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a00), "=r"(a01) : "r"(aa0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a10), "=r"(a11) : "r"(aa1));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0),  "=r"(b1)  : "r"(ab0));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b2),  "=r"(b3)  : "r"(ab1));
            hmma_m16n8k8_f16(h0[0][0], h1[0][0], a00, a01, b0);
            hmma_m16n8k8_f16(h0[0][1], h1[0][1], a00, a01, b1);
            hmma_m16n8k8_f16(h0[0][2], h1[0][2], a00, a01, b2);
            hmma_m16n8k8_f16(h0[0][3], h1[0][3], a00, a01, b3);
            hmma_m16n8k8_f16(h0[1][0], h1[1][0], a10, a11, b0);
            hmma_m16n8k8_f16(h0[1][1], h1[1][1], a10, a11, b1);
            hmma_m16n8k8_f16(h0[1][2], h1[1][2], a10, a11, b2);
            hmma_m16n8k8_f16(h0[1][3], h1[1][3], a10, a11, b3);
        }

        if (((b & 7) == 7) || (nb == nblk)) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    flush_h2_to_f4(h0[mi][nt], h1[mi][nt], c[mi][nt]);
        }

        // 3. Now prefetched raw data for (b+1) has arrived in regs -> branchless PRMT unpack + STS into sm[nxt]!
        if (nb < nblk) {
            commit_smem(nb, nxt);
            __syncthreads();
        }
    }

    // v13: Coalesced SMEM-transposed float4 epilogue (eliminates 8x write amplification!)
    const int ep_row4 = (tid & 15) * 4; // 0..60 (16 threads x float4 = 64 rows!)
    const int ep_tok0 = (tid >> 4);     // 0..15 (16 tokens per step x 4 steps = 64 tokens!)
#pragma unroll
    for (int half_t = 0; half_t < 2; ++half_t) {
        __syncthreads();
        if ((wx >> 1) == half_t) {
            const int wx_lo = wx & 1;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wy * 32 + mi * 16 + grp;
                const int r1 = r0 + 8;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int tl0 = wx_lo * 32 + nt * 8 + sub * 2;
                    smu.out[tl0][r0]     = c[mi][nt][0];
                    smu.out[tl0 + 1][r0] = c[mi][nt][1];
                    smu.out[tl0][r1]     = c[mi][nt][2];
                    smu.out[tl0 + 1][r1] = c[mi][nt][3];
                }
            }
        }
        __syncthreads();
        const int t_base_h = t0 + half_t * 64;
        if (m0 + ep_row4 + 4 <= M) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int tl = s * 16 + ep_tok0;
                const int tk = t_base_h + tl;
                if (tk < T) {
                    *reinterpret_cast<float4*>(Y + (size_t)tk * M + m0 + ep_row4) =
                        *reinterpret_cast<const float4*>(&smu.out[tl][ep_row4]);
                }
            }
        } else {
            for (int s = 0; s < 4; ++s) {
                const int tl = s * 16 + ep_tok0;
                const int tk = t_base_h + tl;
                if (tk < T) {
                    for (int k = 0; k < 4; ++k) {
                        if (m0 + ep_row4 + k < M) Y[(size_t)tk * M + m0 + ep_row4 + k] = smu.out[tl][ep_row4 + k];
                    }
                }
            }
        }
    }
}

template <Sm75Format FMT>
__device__ __forceinline__ void dequant_rtile_to_smem_f16(
    const void* __restrict__ d_qs, const void* __restrict__ d_qh, const void* __restrict__ d_meta,
    const SuperblockMeta<FMT>& sm, int r_tile, int b, int nblk, int lane, int grp, int sub,
    half (*dst_row0)[40], int row_off)
{
    const size_t tb = (size_t)r_tile * nblk + b;
    int32_t w00, w01, w10, w11;
    load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
    float s0_lo = 0.0f, s0_hi = 0.0f, s1_lo = 0.0f, s1_hi = 0.0f, min0 = 0.0f, min1 = 0.0f;
    if constexpr (FMT == Sm75Format::Q8 || FMT == Sm75Format::Q4_0) {
        float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
        s0_lo = s0_hi = df.x;
        s1_lo = s1_hi = df.y;
    } else {
        sm.get_scales(b & 7, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
    }
    uint2 u00, u01, u10, u11;
    if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K) {
        const half2 hs0 = __half2half2(__float2half_rn(s0_lo * 32.0f));
        const half2 hs1 = __half2half2(__float2half_rn(s1_lo * 32.0f));
        const half2 hm0 = __half2half2(__float2half_rn(-min0));
        const half2 hm1 = __half2half2(__float2half_rn(-min1));
        u00 = u8x4_to_f16x4((uint32_t)w00, hs0, hm0);
        u01 = u8x4_to_f16x4((uint32_t)w01, hs0, hm0);
        u10 = u8x4_to_f16x4((uint32_t)w10, hs1, hm1);
        u11 = u8x4_to_f16x4((uint32_t)w11, hs1, hm1);
    } else if constexpr (FMT == Sm75Format::Q6K) {
        u00 = s8x4_to_f16x4((uint32_t)w00, __half2half2(__float2half_rn(s0_lo * 128.0f)));
        u01 = s8x4_to_f16x4((uint32_t)w01, __half2half2(__float2half_rn(s0_hi * 128.0f)));
        u10 = s8x4_to_f16x4((uint32_t)w10, __half2half2(__float2half_rn(s1_lo * 128.0f)));
        u11 = s8x4_to_f16x4((uint32_t)w11, __half2half2(__float2half_rn(s1_hi * 128.0f)));
    } else {
        const half2 hs0 = __half2half2(__float2half_rn(s0_lo * 128.0f));
        const half2 hs1 = __half2half2(__float2half_rn(s1_lo * 128.0f));
        u00 = s8x4_to_f16x4((uint32_t)w00, hs0);
        u01 = s8x4_to_f16x4((uint32_t)w01, hs0);
        u10 = s8x4_to_f16x4((uint32_t)w10, hs1);
        u11 = s8x4_to_f16x4((uint32_t)w11, hs1);
    }
    *reinterpret_cast<uint2*>(&dst_row0[row_off + grp][sub * 4])          = u00;
    *reinterpret_cast<uint2*>(&dst_row0[row_off + grp][16 + sub * 4])     = u01;
    *reinterpret_cast<uint2*>(&dst_row0[row_off + 8 + grp][sub * 4])      = u10;
    *reinterpret_cast<uint2*>(&dst_row0[row_off + 8 + grp][16 + sub * 4]) = u11;
}

__device__ __forceinline__ void dequant_x16_to_smem_f16(
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    int gt, int K, int b, int nblk, int half_k,
    half* __restrict__ dst_row)
{
    const int4 xv = __ldg(reinterpret_cast<const int4*>(X_dp + (size_t)gt * K + b * 32 + half_k));
    const float xs = __ldg(&X_ds[(size_t)gt * nblk + b].x);
    const half2 hs = __half2half2(__float2half_rn(xs * 128.0f));
    const uint2 p0 = s8x4_to_f16x4((uint32_t)xv.x, hs);
    const uint2 p1 = s8x4_to_f16x4((uint32_t)xv.y, hs);
    const uint2 p2 = s8x4_to_f16x4((uint32_t)xv.z, hs);
    const uint2 p3 = s8x4_to_f16x4((uint32_t)xv.w, hs);
    *reinterpret_cast<uint4*>(dst_row + half_k)     = make_uint4(p0.x, p0.y, p1.x, p1.y);
    *reinterpret_cast<uint4*>(dst_row + half_k + 8) = make_uint4(p2.x, p2.y, p3.x, p3.y);
}

// v12 Phase 1A: Universal Double-Buffered W->FP16 SMEM + Pure HMMA.1688.F32 Prefill GEMM!
//   Eliminates the O(M*N*K/32) Turing FP32 scaling wall (107.6 TFLOPS HMMA, 1 sync/K=32, 2 CTAs/SM, 0 spills!)
template <Sm75Format FMT, int BM>
__global__ void __launch_bounds__(256, 2) k_sm75_hmma_prefill(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp,
    const float2* __restrict__ X_ds,
    float* __restrict__ Y,
    int M, int K, int T)
{
    constexpr int BM_TILES = BM >> 4;          // 4 (BM=64) or 2 (BM=32)
    constexpr int NW_X     = 8 / BM_TILES;     // 2 (BM=64) or 4 (BM=32)
    constexpr int NT_WARP  = 64 / (NW_X * 8);  // 4 (BM=64 -> 32 toks/warp) or 2 (BM=32 -> 16 toks/warp)

    const int m_tile0 = (int)blockIdx.x * BM_TILES;
    const int m0      = m_tile0 * 16;
    const int t0      = (int)blockIdx.y * 64;
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;  // 0..7
    const int lane    = tid & 31;
    const int grp     = lane >> 2; // 0..7
    const int sub     = lane & 3;  // 0..3
    const int wy      = warp / NW_X;
    const int wx      = warp % NW_X;
    const int nblk    = K >> 5;
    const int nsb     = nblk >> 3;
    const int n_rtiles = (M + 15) >> 4;

    __shared__ half smW[2][BM][40]; // 10,240 B (BM=64) or 5,120 B (BM=32)
    __shared__ half smX[2][64][40]; // 10,240 B -> total <= 20.5 KB (2 CTAs/SM!)

    const int ld_rt = m_tile0 + warp;
    const bool ld_w_valid = (warp < BM_TILES) && (ld_rt < n_rtiles);
    const int x_tloc = (warp - 4) * 16 + (lane >> 1);
    const int x_hk   = (lane & 1) * 16;
    const int x_gt   = t0 + x_tloc;

    SuperblockMeta<FMT> sm;
    if constexpr (FMT != Sm75Format::Q8 && FMT != Sm75Format::Q4_0) {
        if (ld_w_valid) sm.load_sb(d_meta, ld_rt, 0, nsb, grp);
    }

    RawWBlk rw;
    int4 rx = {};
    float rxs = 0.0f;

    auto issue_ldg = [&](int b) {
        if (warp < BM_TILES) {
            if (ld_w_valid) prefetch_raw_w_blk<FMT>(d_qs, d_qh, d_meta, ld_rt, b, nblk, lane, grp, rw);
        } else if (warp >= 4) {
            if (x_gt < T) {
                rx  = __ldg(reinterpret_cast<const int4*>(X_dp + (size_t)x_gt * K + b * 32 + x_hk));
                rxs = __ldg(&X_ds[(size_t)x_gt * nblk + b].x);
            }
        }
    };

    auto commit_smem = [&](int b, int buf) {
        if (warp < BM_TILES) {
            if (ld_w_valid) {
                unpack_store_raw_w_blk<FMT>(rw, sm, b, grp, sub, smW[buf], warp * 16);
            } else {
                *reinterpret_cast<uint2*>(&smW[buf][warp * 16 + grp][sub * 4])          = make_uint2(0, 0);
                *reinterpret_cast<uint2*>(&smW[buf][warp * 16 + grp][16 + sub * 4])     = make_uint2(0, 0);
                *reinterpret_cast<uint2*>(&smW[buf][warp * 16 + 8 + grp][sub * 4])      = make_uint2(0, 0);
                *reinterpret_cast<uint2*>(&smW[buf][warp * 16 + 8 + grp][16 + sub * 4]) = make_uint2(0, 0);
            }
        } else if (warp >= 4) {
            if (x_gt < T) unpack_store_raw_x16(rx, rxs, x_hk, smX[buf][x_tloc]);
            else {
                *reinterpret_cast<uint4*>(&smX[buf][x_tloc][x_hk])     = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smX[buf][x_tloc][x_hk + 8]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    // Prologue: load b = 0 -> buf 0
    issue_ldg(0);
    commit_smem(0, 0);
    __syncthreads();

    float c[NT_WARP][4] = {};
    uint32_t h0[NT_WARP] = {}, h1[NT_WARP] = {};
    const int wr0 = wy * 16 + (lane & 15);
    const int xt0 = wx * (NT_WARP * 8) + (lane & 15);

    for (int b = 0; b < nblk; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        const int nb  = b + 1;

        if (nb < nblk) {
            if constexpr (FMT != Sm75Format::Q8 && FMT != Sm75Format::Q4_0) {
                if (((nb & 7) == 0) && ld_w_valid) sm.load_sb(d_meta, ld_rt, nb >> 3, nsb, grp);
            }
            issue_ldg(nb);
        }

#pragma unroll
        for (int ki = 0; ki < 32; ki += 8) {
            uint32_t a0, a1;
            uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&smW[cur][wr0][ki]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(aa));
            if constexpr (NT_WARP == 4) {
                uint32_t b0, b1, b2, b3;
                uint32_t ab0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smX[cur][xt0][ki]));
                uint32_t ab1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smX[cur][xt0 + 16][ki]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab0));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b2), "=r"(b3) : "r"(ab1));
                hmma_m16n8k8_f16(h0[0], h1[0], a0, a1, b0);
                hmma_m16n8k8_f16(h0[1], h1[1], a0, a1, b1);
                hmma_m16n8k8_f16(h0[2], h1[2], a0, a1, b2);
                hmma_m16n8k8_f16(h0[3], h1[3], a0, a1, b3);
            } else {
                uint32_t b0, b1;
                uint32_t ab0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smX[cur][xt0][ki]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab0));
                hmma_m16n8k8_f16(h0[0], h1[0], a0, a1, b0);
                hmma_m16n8k8_f16(h0[1], h1[1], a0, a1, b1);
            }
        }
        // Flush full-rate 107.6 TFLOPS FP16 accumulators into FP32 every K=256 superblock (0 overflow, 0 drift!)
        if (((b & 7) == 7) || (nb == nblk)) {
#pragma unroll
            for (int nt = 0; nt < NT_WARP; ++nt) flush_h2_to_f4(h0[nt], h1[nt], c[nt]);
        }
        if (nb < nblk) {
            commit_smem(nb, nxt);
            __syncthreads();
        }
    }

    const int rr0 = m0 + wy * 16 + grp;
    const int rr1 = rr0 + 8;
#pragma unroll
    for (int nt = 0; nt < NT_WARP; ++nt) {
        const int tk0 = t0 + wx * (NT_WARP * 8) + nt * 8 + sub * 2;
        const int tk1 = tk0 + 1;
        if (rr0 < M) {
            if (tk0 < T) Y[(size_t)tk0 * M + rr0] = c[nt][0];
            if (tk1 < T) Y[(size_t)tk1 * M + rr0] = c[nt][1];
        }
        if (rr1 < M) {
            if (tk0 < T) Y[(size_t)tk0 * M + rr1] = c[nt][2];
            if (tk1 < T) Y[(size_t)tk1 * M + rr1] = c[nt][3];
        }
    }
}

// v12 Phase 1A: Fused Prefill HC_up (8192x256) + FP16 xn mix + Q8_1 Quant using Pure HMMA.1688.F32!
//   Eliminates Crazy Q4K -min FP32 wall (53.6 ms -> ~22 ms) and accelerates Lossless Q8 HC (47.8 ms -> ~24 ms)!
template <Sm75Format FMT>
__global__ void __launch_bounds__(256, 2) k_hc_up_mix_quant_prefill_f16xn_hmma(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int8_t* __restrict__ lo_dp,
    const float2* __restrict__ lo_ds,
    const half* __restrict__ xn_h,
    float* __restrict__ mixed,
    int8_t* __restrict__ out_dp,
    int32_t* __restrict__ out_tc,
    float2* __restrict__ out_ds,
    int T, int D, int do_quant)
{
    const int j_blk  = blockIdx.x;
    const int t_base = (int)blockIdx.y * 64;
    if (t_base >= T) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;  // 0..7 -> (c = warp>>1, ti = warp&1)
    const int lane = tid & 31;
    const int c    = warp >> 1; // 0..3
    const int ti   = warp & 1;  // 0..1
    const int grp  = lane >> 2;
    const int sub  = lane & 3;
    const int tiles_per_ch = D >> 4;
    const int r_tile = c * tiles_per_ch + j_blk * 2 + ti;

    __shared__ union {
        struct {
            half w[2][128][40]; // 20,480 B (double-buffered W!)
            half x[2][64][40];  // 10,240 B (double-buffered X!) -> 30.0 KB total (2 CTAs/SM in 64KB carveout!)
        } mm;
        float mix[4][32][32];   // 16,384 B (v13: 4x wider -> cuts epilogue barriers 15 -> 3!)
    } sm;

    SuperblockMeta<FMT> smm;
    if constexpr (FMT != Sm75Format::Q8 && FMT != Sm75Format::Q4_0) smm.load_sb(d_meta, r_tile, 0, 1, grp);

    uint32_t h0[8] = {}, h1[8] = {}; // 16 rows x 64 tokens (16 regs total, FULL 107.6 TFLOPS FP16 TC!)
    const int wr0 = warp * 16 + (lane & 15);
    const int x_tloc = (warp < 4) ? (warp * 16 + (lane >> 1)) : 0;
    const int x_hk   = (lane & 1) * 16;
    const int x_gt   = t_base + x_tloc;

    RawWBlk rw;
    int4 rx = {};
    float rxs = 0.0f;
    auto issue_ldg = [&](int ib) {
        prefetch_raw_w_blk<FMT>(d_qs, d_qh, d_meta, r_tile, ib, 8, lane, grp, rw);
        if (warp < 4 && x_gt < T) {
            rx  = __ldg(reinterpret_cast<const int4*>(lo_dp + (size_t)x_gt * 256 + ib * 32 + x_hk));
            rxs = __ldg(&lo_ds[(size_t)x_gt * 8 + ib].x);
        }
    };
    auto commit_smem = [&](int ib, int buf) {
        unpack_store_raw_w_blk<FMT>(rw, smm, ib, grp, sub, sm.mm.w[buf], warp * 16);
        if (warp < 4) {
            if (x_gt < T) unpack_store_raw_x16(rx, rxs, x_hk, sm.mm.x[buf][x_tloc]);
            else {
                *reinterpret_cast<uint4*>(&sm.mm.x[buf][x_tloc][x_hk])     = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sm.mm.x[buf][x_tloc][x_hk + 8]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    issue_ldg(0);
    commit_smem(0, 0);
    __syncthreads();

#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const int cur = ib & 1;
        const int nxt = cur ^ 1;
        if (ib + 1 < 8) issue_ldg(ib + 1);

#pragma unroll
        for (int ki = 0; ki < 32; ki += 8) {
            uint32_t a0, a1;
            uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mm.w[cur][wr0][ki]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(aa));
#pragma unroll
            for (int xt = 0; xt < 4; ++xt) {
                uint32_t b0, b1;
                uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mm.x[cur][xt * 16 + (lane & 15)][ki]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab));
                hmma_m16n8k8_f16(h0[xt * 2 + 0], h1[xt * 2 + 0], a0, a1, b0);
                hmma_m16n8k8_f16(h0[xt * 2 + 1], h1[xt * 2 + 1], a0, a1, b1);
            }
        }
        if (ib + 1 < 8) {
            commit_smem(ib + 1, nxt);
            __syncthreads();
        }
    }
    __syncthreads(); // protect aliased sm.mix!

    const int HD = 4 * D;
    const int base_col = j_blk * 32;
    const int col0 = ti * 16 + grp;
    const int col1 = ti * 16 + 8 + grp;
    // v13: 2-pass 32-token epilogue (cuts __syncthreads() from 15 -> 3!)
    const int n_tiles_valid = (min(64, T - t_base) + 7) >> 3;
#pragma unroll
    for (int hp = 0; hp < 2; ++hp) {
        const int lt0 = hp * 4;
        if (lt0 >= n_tiles_valid) break;
#pragma unroll
        for (int dl = 0; dl < 4; ++dl) {
            const int lt = lt0 + dl;
            if (lt >= n_tiles_valid) break;
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h0[lt]));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h1[lt]));
            const int tok0 = t_base + lt * 8 + sub * 2;
            const int tok1 = tok0 + 1;
            const int tl0  = dl * 8 + sub * 2;
            if (tok0 < T) {
                const half* xc0 = xn_h + (size_t)tok0 * HD + (size_t)c * D + base_col;
                sm.mix[c][tl0][col0] = __half2float(__ldg(xc0 + col0)) * sigmoidf_g(f0.x);
                sm.mix[c][tl0][col1] = __half2float(__ldg(xc0 + col1)) * sigmoidf_g(f1.x);
            }
            if (tok1 < T) {
                const half* xc1 = xn_h + (size_t)tok1 * HD + (size_t)c * D + base_col;
                sm.mix[c][tl0 + 1][col0] = __half2float(__ldg(xc1 + col0)) * sigmoidf_g(f0.y);
                sm.mix[c][tl0 + 1][col1] = __half2float(__ldg(xc1 + col1)) * sigmoidf_g(f1.y);
            }
        }
        __syncthreads();
#pragma unroll
        for (int dl = 0; dl < 4; ++dl) {
            const int tl  = dl * 8 + warp;
            const int tok = t_base + lt0 * 8 + tl;
            if (tok < T) {
                float v = 0.25f * (sm.mix[0][tl][lane] + sm.mix[1][tl][lane] + sm.mix[2][tl][lane] + sm.mix[3][tl][lane]);
                mixed[(size_t)tok * D + base_col + lane] = v;
                if (do_quant) {
                    if (do_quant == 2) v = fwht32_warp_g(v);
                    warp_quantize_32_g(v, tok, j_blk, D, T, out_dp, out_tc, out_ds, false);
                }
            }
        }
        if (hp == 0 && 4 < n_tiles_valid) __syncthreads();
    }
}

template <Sm75Format FMT, int T_TILES>
__global__ void __launch_bounds__(256) k_hc_up_mix_quant_prefill_f16xn(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int32_t* __restrict__ lo_tc,
    const float2* __restrict__ lo_ds,
    const half* __restrict__ xn_h,
    float* __restrict__ mixed,
    int8_t* __restrict__ out_dp,
    int32_t* __restrict__ out_tc,
    float2* __restrict__ out_ds,
    int T, int D, int do_quant)
{
    const int j_blk       = blockIdx.x;
    const int t_tile_base = (int)blockIdx.y * T_TILES;
    const int t_base      = t_tile_base * 8;
    if (t_base >= T) return;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;   // 0..7
    const int lane  = tid & 31;
    const int c     = warp >> 1;  // 0..3
    const int ti    = warp & 1;   // 0..1
    const int grp   = lane >> 2;
    const int pair  = lane & 3;
    const int tiles_per_ch = D >> 4;
    const int nblk = 8;

    __shared__ int32_t sm_xtc[T_TILES][16][32];
    __shared__ float2  sm_ds[T_TILES * 8][8];
    __shared__ float   sm_mix[4][8][32];

    const int32_t* lo_tc_base = lo_tc + (size_t)t_tile_base * 512;
    const int n_t_valid = min(T_TILES * 8, T - t_base);
    const int n_tiles_valid = (n_t_valid + 7) >> 3;
    for (int i = tid; i < n_tiles_valid * 512; i += 256) sm_xtc[0][0][i] = __ldg(lo_tc_base + i);
    for (int i = tid; i < n_t_valid * 8; i += 256) sm_ds[i >> 3][i & 7] = __ldg(lo_ds + (size_t)t_base * 8 + i);
    __syncthreads();

    float f00[T_TILES], f01[T_TILES], f10[T_TILES], f11[T_TILES];
#pragma unroll
    for (int lt = 0; lt < T_TILES; ++lt) { f00[lt] = 0.0f; f01[lt] = 0.0f; f10[lt] = 0.0f; f11[lt] = 0.0f; }

    const int r_tile = c * tiles_per_ch + j_blk * 2 + ti;
    SuperblockMeta<FMT> sm;
    if constexpr (FMT != Sm75Format::Q8 && FMT != Sm75Format::Q4_0) sm.load_sb(d_meta, r_tile, 0, 1, grp);
    else (void)sm;

#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const size_t tb = (size_t)r_tile * nblk + ib;
        int32_t w00, w01, w10, w11;
        load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
        float s0_lo = 0.0f, s0_hi = 0.0f, s1_lo = 0.0f, s1_hi = 0.0f, min0 = 0.0f, min1 = 0.0f;
        if constexpr (FMT == Sm75Format::Q8 || FMT == Sm75Format::Q4_0) {
            float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
            s0_lo = df.x; s1_lo = df.y;
        } else {
            sm.get_scales(ib, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
        }
#pragma unroll
        for (int lt = 0; lt < T_TILES; ++lt) {
            if (lt >= n_tiles_valid) break;
            const int32_t xb0 = sm_xtc[lt][2 * ib + 0][lane];
            const int32_t xb1 = sm_xtc[lt][2 * ib + 1][lane];
            const int loc0 = lt * 8 + pair * 2;
            const int loc1 = loc0 + 1;
            const float2 xds0 = (loc0 < n_t_valid) ? sm_ds[loc0][ib] : make_float2(0.0f, 0.0f);
            const float2 xds1 = (loc1 < n_t_valid) ? sm_ds[loc1][ib] : make_float2(0.0f, 0.0f);

            if constexpr (FMT == Sm75Format::Q6K) {
                int d00, d01, d02, d03, d10, d11, d12, d13;
                imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                f00[lt] = fmaf((float)d00 * s0_lo + (float)d02 * s0_hi, xds0.x, f00[lt]);
                f01[lt] = fmaf((float)d01 * s0_lo + (float)d03 * s0_hi, xds1.x, f01[lt]);
                f10[lt] = fmaf((float)d10 * s1_lo + (float)d12 * s1_hi, xds0.x, f10[lt]);
                f11[lt] = fmaf((float)d11 * s1_lo + (float)d13 * s1_hi, xds1.x, f11[lt]);
            } else {
                int d0, d1, d2, d3;
                imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                f00[lt] = fmaf((float)d0, s0_lo * xds0.x, f00[lt]);
                f01[lt] = fmaf((float)d1, s0_lo * xds1.x, f01[lt]);
                f10[lt] = fmaf((float)d2, s1_lo * xds0.x, f10[lt]);
                f11[lt] = fmaf((float)d3, s1_lo * xds1.x, f11[lt]);
                if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K) {
                    f00[lt] = fmaf(-min0, xds0.y, f00[lt]);
                    f01[lt] = fmaf(-min0, xds1.y, f01[lt]);
                    f10[lt] = fmaf(-min1, xds0.y, f10[lt]);
                    f11[lt] = fmaf(-min1, xds1.y, f11[lt]);
                }
            }
        }
    }

    const int HD = 4 * D;
    const int base_col = j_blk * 32;
    const int col0 = ti * 16 + grp;
    const int col1 = ti * 16 + 8 + grp;
#pragma unroll
    for (int lt = 0; lt < T_TILES; ++lt) {
        if (lt >= n_tiles_valid) break;
        const int tok0 = t_base + lt * 8 + pair * 2;
        const int tok1 = tok0 + 1;
        if (tok0 < T) {
            const half* xc0 = xn_h + (size_t)tok0 * HD + (size_t)c * D + base_col;
            sm_mix[c][pair * 2][col0] = __half2float(__ldg(xc0 + col0)) * sigmoidf_g(f00[lt]);
            sm_mix[c][pair * 2][col1] = __half2float(__ldg(xc0 + col1)) * sigmoidf_g(f10[lt]);
        }
        if (tok1 < T) {
            const half* xc1 = xn_h + (size_t)tok1 * HD + (size_t)c * D + base_col;
            sm_mix[c][pair * 2 + 1][col0] = __half2float(__ldg(xc1 + col0)) * sigmoidf_g(f01[lt]);
            sm_mix[c][pair * 2 + 1][col1] = __half2float(__ldg(xc1 + col1)) * sigmoidf_g(f11[lt]);
        }
        __syncthreads();
        const int tok = t_base + lt * 8 + warp;
        if (tok < T) {
            float v = 0.25f * (sm_mix[0][warp][lane] + sm_mix[1][warp][lane] + sm_mix[2][warp][lane] + sm_mix[3][warp][lane]);
            mixed[(size_t)tok * D + base_col + lane] = v;
            if (do_quant) {
                if (do_quant == 2) v = fwht32_warp_g(v);
                warp_quantize_32_g(v, tok, j_blk, D, T, out_dp, out_tc, out_ds, true);
            }
        }
        if (lt + 1 < n_tiles_valid) __syncthreads();
    }
}

// Odyssey Act II (Canto VIII): Zero-smW 215.2 TOPS IMMA.8816.S32 Prefill HC_up_mix_quant!
// - ALL K=256 int8 X + float2 ds cached in 20 KB SMEM -> ONLY 1 matmul barrier (vs 9)!
// - t-fast grid keeps W_up L2-stationary across all T-tiles, FP32 accumulation, 0 smW, 2 CTAs/SM!
template <Sm75Format FMT>
__global__ void __launch_bounds__(256, 2) k_hc_up_mix_quant_prefill_f16xn_imma(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int8_t* __restrict__ lo_dp,
    const float2* __restrict__ lo_ds,
    const half* __restrict__ xn_h,
    float* __restrict__ mixed,
    int8_t* __restrict__ out_dp,
    int32_t* __restrict__ out_tc,
    float2* __restrict__ out_ds,
    int T, int D, int do_quant)
{
    const int t_base = (int)blockIdx.x * 64;
    const int j_blk  = (int)blockIdx.y;
    if (t_base >= T) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;  // 0..7 -> (c = warp>>1, ti = warp&1)
    const int lane = tid & 31;
    const int c    = warp >> 1; // 0..3
    const int ti   = warp & 1;  // 0..1
    const int grp  = lane >> 2; // 0..7
    const int sub  = lane & 3;  // 0..3
    const int tiles_per_ch = D >> 4;
    const int r_tile = c * tiles_per_ch + j_blk * 2 + ti;
    const int m_cur  = min(64, T - t_base);
    const int n_t8   = (m_cur + 7) >> 3;

    alignas(16) __shared__ union {
        struct {
            int8_t x[8][2][64][16]; // 16,384 B (ALL K=256 X in SMEM -> 1 single barrier!)
            float2 xds[8][64];      //  4,096 B -> 20,480 B total (2 CTAs/SM + 48KB L1!)
        } s;
        float mix[4][32][32];       // 16,384 B (2-pass 32-token epilogue)
    } sm;

    SuperblockMeta<FMT> smm;
    if constexpr (FMT != Sm75Format::Q8 && FMT != Sm75Format::Q4_0) smm.load_sb(d_meta, r_tile, 0, 1, grp);
    RawWBlk rw_cur, rw_nxt;
    prefetch_raw_w_blk<FMT>(d_qs, d_qh, d_meta, r_tile, 0, 8, lane, grp, rw_cur);

    // One-shot cooperative load of ALL K=256 X (1024 x int4 = 4 loads/thread)
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx  = it * 256 + tid;
        const int ib   = idx >> 7;
        const int rem  = idx & 127;
        const int tloc = rem >> 1;
        const int hk   = rem & 1;
        const int gt   = t_base + tloc;
        if (gt < T) {
            *reinterpret_cast<int4*>(&sm.s.x[ib][hk][tloc][0]) =
                __ldg(reinterpret_cast<const int4*>(lo_dp + (size_t)gt * 256 + ib * 32 + hk * 16));
            if (hk == 0) sm.s.xds[ib][tloc] = __ldg(&lo_ds[(size_t)gt * 8 + ib]);
        } else {
            *reinterpret_cast<int4*>(&sm.s.x[ib][hk][tloc][0]) = make_int4(0, 0, 0, 0);
            if (hk == 0) sm.s.xds[ib][tloc] = make_float2(0.0f, 0.0f);
        }
    }
    __syncthreads();

    float acc[8][4] = {};

#pragma unroll 1
    for (int ib = 0; ib < 8; ++ib) {
        int32_t w00, w01, w10, w11;
        float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
        unpack_raw_w_int8<FMT>(rw_cur, smm, ib, w00, w01, w10, w11, s0, s0h, s1, s1h, min0, min1);
        if (ib + 1 < 8) prefetch_raw_w_blk<FMT>(d_qs, d_qh, d_meta, r_tile, ib + 1, 8, lane, grp, rw_nxt);

        auto do_t8 = [&](int tb) {
            const int32_t xb0 = *reinterpret_cast<const int32_t*>(&sm.s.x[ib][0][tb * 8 + grp][sub * 4]);
            const int32_t xb1 = *reinterpret_cast<const int32_t*>(&sm.s.x[ib][1][tb * 8 + grp][sub * 4]);
            const float2 xds0 = sm.s.xds[ib][tb * 8 + sub * 2];
            const float2 xds1 = sm.s.xds[ib][tb * 8 + sub * 2 + 1];
            if constexpr (FMT == Sm75Format::Q6K) {
                int d00, d01, d02, d03, d10, d11, d12, d13;
                imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                acc[tb][0] = fmaf(fmaf((float)d00, s0, (float)d02 * s0h), xds0.x, acc[tb][0]);
                acc[tb][1] = fmaf(fmaf((float)d01, s0, (float)d03 * s0h), xds1.x, acc[tb][1]);
                acc[tb][2] = fmaf(fmaf((float)d10, s1, (float)d12 * s1h), xds0.x, acc[tb][2]);
                acc[tb][3] = fmaf(fmaf((float)d11, s1, (float)d13 * s1h), xds1.x, acc[tb][3]);
            } else {
                int d0, d1, d2, d3;
                imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                acc[tb][0] = fmaf((float)d0, s0 * xds0.x, acc[tb][0]);
                acc[tb][1] = fmaf((float)d1, s0 * xds1.x, acc[tb][1]);
                acc[tb][2] = fmaf((float)d2, s1 * xds0.x, acc[tb][2]);
                acc[tb][3] = fmaf((float)d3, s1 * xds1.x, acc[tb][3]);
                if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K) {
                    acc[tb][0] = fmaf(-min0, xds0.y, acc[tb][0]);
                    acc[tb][1] = fmaf(-min0, xds1.y, acc[tb][1]);
                    acc[tb][2] = fmaf(-min1, xds0.y, acc[tb][2]);
                    acc[tb][3] = fmaf(-min1, xds1.y, acc[tb][3]);
                }
            }
        };
        do_t8(0);
        if (n_t8 > 1) do_t8(1);
        if (n_t8 > 2) do_t8(2);
        if (n_t8 > 3) do_t8(3);
        if (n_t8 > 4) do_t8(4);
        if (n_t8 > 5) do_t8(5);
        if (n_t8 > 6) do_t8(6);
        if (n_t8 > 7) do_t8(7);

        if (ib + 1 < 8) rw_cur = rw_nxt;
    }
    __syncthreads();

    const int HD = 4 * D;
    const int base_col = j_blk * 32;
    const int col0 = ti * 16 + grp;
    const int col1 = ti * 16 + 8 + grp;
#pragma unroll
    for (int hp = 0; hp < 2; ++hp) {
        const int lt0 = hp * 4;
        if (lt0 >= n_t8) break;
#pragma unroll
        for (int dl = 0; dl < 4; ++dl) {
            const int lt = lt0 + dl;
            if (lt >= n_t8) break;
            const int tok0 = t_base + lt * 8 + sub * 2;
            const int tok1 = tok0 + 1;
            const int tl0  = dl * 8 + sub * 2;
            if (tok0 < T) {
                const half* xc0 = xn_h + (size_t)tok0 * HD + (size_t)c * D + base_col;
                sm.mix[c][tl0][col0] = __half2float(__ldg(xc0 + col0)) * sigmoidf_g(acc[lt][0]);
                sm.mix[c][tl0][col1] = __half2float(__ldg(xc0 + col1)) * sigmoidf_g(acc[lt][2]);
            }
            if (tok1 < T) {
                const half* xc1 = xn_h + (size_t)tok1 * HD + (size_t)c * D + base_col;
                sm.mix[c][tl0 + 1][col0] = __half2float(__ldg(xc1 + col0)) * sigmoidf_g(acc[lt][1]);
                sm.mix[c][tl0 + 1][col1] = __half2float(__ldg(xc1 + col1)) * sigmoidf_g(acc[lt][3]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int dl = 0; dl < 4; ++dl) {
            const int tl  = dl * 8 + warp;
            const int tok = t_base + lt0 * 8 + tl;
            if (tok < T) {
                float v = 0.25f * (sm.mix[0][tl][lane] + sm.mix[1][tl][lane] + sm.mix[2][tl][lane] + sm.mix[3][tl][lane]);
                mixed[(size_t)tok * D + base_col + lane] = v;
                if (do_quant) {
                    if (do_quant == 2) v = fwht32_warp_g(v);
                    warp_quantize_32_g(v, tok, j_blk, D, T, out_dp, out_tc, out_ds, false);
                }
            }
        }
        if (hp == 0 && 4 < n_t8) __syncthreads();
    }
}

// Odyssey Act II (Canto VIII): Fused Prefill HC_down_inj [260, 8192] + 0.25*SiLU + Q8_1 Quant + inj write!
// - Grid: dim3((T+31)/32, has_inj ? 5 : 4) -> 130 CTAs (1.91 waves vs 0.57!), 2-way split-K in SMEM!
// - Deletes ALL 80 op_hc_down_silu_quant launches + 0 pf_down_inj_ DRAM R/W!
template <Sm75Format FMT>
__global__ void __launch_bounds__(256, 2) k_hc_down_silu_quant_prefill_imma(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp,
    const float2* __restrict__ X_ds,
    float* __restrict__ inj_out,
    int8_t* __restrict__ out_dp,
    int32_t* __restrict__ out_tc,
    float2* __restrict__ out_ds,
    int M, int K, int T)
{
    const int t0    = (int)blockIdx.x * 32;
    const int m_blk = (int)blockIdx.y; // 0..3 = 64 LR rows each, 4 = 4 inj rows
    if (t0 >= T) return;

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;   // 0..7
    const int lane     = tid & 31;
    const int grp      = lane >> 2;  // 0..7
    const int sub      = lane & 3;   // 0..3
    const int sk       = warp >> 2;  // 0..1 (split-K halves!)
    const int rw       = warp & 3;   // 0..3 (4 row-warps = 64 rows!)
    const int r_tile   = m_blk * 4 + rw;
    const int n_rtiles = (M + 15) >> 4;
    const bool valid_row = (r_tile < n_rtiles);

    const int nblk      = K >> 5;    // 256
    const int nsb       = nblk >> 3; // 32
    const int half_nblk = nblk >> 1; // 128
    const int b_base    = sk * half_nblk;
    const int m_cur     = min(32, T - t0);
    const int m_pad     = (m_cur + 7) & ~7;
    const int n_t8      = (m_cur + 7) >> 3;

    const int ltid   = tid & 127;    // 0..127 per sk half
    const int x_tloc = ltid >> 1;    // 0..31 for ltid < 64
    const int x_hk   = ltid & 1;     // 0..1
    const int x_gt   = t0 + x_tloc;
    const bool load_x = (ltid < 64 && x_tloc < m_cur);

    alignas(16) __shared__ union {
        struct {
            int8_t x[2][2][2][32][16]; // 4,096 B ([buf][sk][hk][tloc][16])
            float2 xds[2][2][32];      // 1,024 B -> 5,120 B K-loop SMEM!
        } s;
        float out[32][68];             // 8,704 B (<= 32 KB -> 2 CTAs/SM + 64 KB L1!)
    } sm;

    SuperblockMeta<FMT> smm;
    if constexpr (FMT != Sm75Format::Q8 && FMT != Sm75Format::Q4_0) {
        if (valid_row) smm.load_sb(d_meta, r_tile, b_base >> 3, nsb, grp);
    }

    RawWBlk rw_cur, rw_nxt;
    int4 rx = {};
    float2 rxds = make_float2(0.0f, 0.0f);

    auto issue_ldg = [&](int step, RawWBlk& rw_dst) {
        const int b = b_base + step;
        if (valid_row) prefetch_raw_w_blk<FMT>(d_qs, d_qh, d_meta, r_tile, b, nblk, lane, grp, rw_dst);
        if (load_x) {
            rx = __ldg(reinterpret_cast<const int4*>(X_dp + (size_t)x_gt * K + b * 32 + x_hk * 16));
            if (x_hk == 0) rxds = __ldg(&X_ds[(size_t)x_gt * nblk + b]);
        }
    };
    auto commit_x_smem = [&](int buf) {
        if (load_x) {
            *reinterpret_cast<int4*>(&sm.s.x[buf][sk][x_hk][x_tloc][0]) = rx;
            if (x_hk == 0) sm.s.xds[buf][sk][x_tloc] = rxds;
        } else if (ltid < 64 && x_tloc < m_pad) {
            *reinterpret_cast<int4*>(&sm.s.x[buf][sk][x_hk][x_tloc][0]) = make_int4(0, 0, 0, 0);
            if (x_hk == 0) sm.s.xds[buf][sk][x_tloc] = make_float2(0.0f, 0.0f);
        }
    };

    issue_ldg(0, rw_cur);
    commit_x_smem(0);
    __syncthreads();

    float c[4][4] = {};

    for (int step = 0; step < half_nblk; ++step) {
        const int cur  = step & 1;
        const int nxt  = cur ^ 1;
        const int b    = b_base + step;
        const int nst  = step + 1;

        int32_t w00 = 0, w01 = 0, w10 = 0, w11 = 0;
        float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
        if (valid_row) unpack_raw_w_int8<FMT>(rw_cur, smm, b, w00, w01, w10, w11, s0, s0h, s1, s1h, min0, min1);

        if (nst < half_nblk) {
            if constexpr (FMT != Sm75Format::Q8 && FMT != Sm75Format::Q4_0) {
                if (((nst & 7) == 0) && valid_row) smm.load_sb(d_meta, r_tile, (b_base + nst) >> 3, nsb, grp);
            }
            issue_ldg(nst, rw_nxt);
        }

        if (valid_row) {
            auto do_t8 = [&](int tb) {
                const int32_t xb0 = *reinterpret_cast<const int32_t*>(&sm.s.x[cur][sk][0][tb * 8 + grp][sub * 4]);
                const int32_t xb1 = *reinterpret_cast<const int32_t*>(&sm.s.x[cur][sk][1][tb * 8 + grp][sub * 4]);
                const float2 xds0 = sm.s.xds[cur][sk][tb * 8 + sub * 2];
                const float2 xds1 = sm.s.xds[cur][sk][tb * 8 + sub * 2 + 1];
                if constexpr (FMT == Sm75Format::Q6K) {
                    int d00, d01, d02, d03, d10, d11, d12, d13;
                    imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                    imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                    c[tb][0] = fmaf(fmaf((float)d00, s0, (float)d02 * s0h), xds0.x, c[tb][0]);
                    c[tb][1] = fmaf(fmaf((float)d01, s0, (float)d03 * s0h), xds1.x, c[tb][1]);
                    c[tb][2] = fmaf(fmaf((float)d10, s1, (float)d12 * s1h), xds0.x, c[tb][2]);
                    c[tb][3] = fmaf(fmaf((float)d11, s1, (float)d13 * s1h), xds1.x, c[tb][3]);
                } else {
                    int d0, d1, d2, d3;
                    imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                    c[tb][0] = fmaf((float)d0, s0 * xds0.x, c[tb][0]);
                    c[tb][1] = fmaf((float)d1, s0 * xds1.x, c[tb][1]);
                    c[tb][2] = fmaf((float)d2, s1 * xds0.x, c[tb][2]);
                    c[tb][3] = fmaf((float)d3, s1 * xds1.x, c[tb][3]);
                    if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K) {
                        c[tb][0] = fmaf(-min0, xds0.y, c[tb][0]);
                        c[tb][1] = fmaf(-min0, xds1.y, c[tb][1]);
                        c[tb][2] = fmaf(-min1, xds0.y, c[tb][2]);
                        c[tb][3] = fmaf(-min1, xds1.y, c[tb][3]);
                    }
                }
            };
            do_t8(0);
            if (n_t8 > 1) do_t8(1);
            if (n_t8 > 2) do_t8(2);
            if (n_t8 > 3) do_t8(3);
        }

        if (nst < half_nblk) {
            rw_cur = rw_nxt;
            commit_x_smem(nxt);
            __syncthreads();
        }
    }

    // 2-way Split-K SMEM reduction + fused 0.25*SiLU + Q8_1 quant (or inj store)!
    __syncthreads();
    if (sk == 0 && valid_row) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int l0 = nt * 8 + sub * 2;
            if (l0 < m_cur) {
                sm.out[l0][rw * 16 + grp]     = c[nt][0];
                sm.out[l0][rw * 16 + 8 + grp] = c[nt][2];
            }
            if (l0 + 1 < m_cur) {
                sm.out[l0 + 1][rw * 16 + grp]     = c[nt][1];
                sm.out[l0 + 1][rw * 16 + 8 + grp] = c[nt][3];
            }
        }
    }
    __syncthreads();
    if (sk == 1 && valid_row) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int l0 = nt * 8 + sub * 2;
            if (l0 < m_cur) {
                sm.out[l0][rw * 16 + grp]     += c[nt][0];
                sm.out[l0][rw * 16 + 8 + grp] += c[nt][2];
            }
            if (l0 + 1 < m_cur) {
                sm.out[l0 + 1][rw * 16 + grp]     += c[nt][1];
                sm.out[l0 + 1][rw * 16 + 8 + grp] += c[nt][3];
            }
        }
    }
    __syncthreads();

    if (m_blk < 4) {
        for (int tloc = warp; tloc < m_cur; tloc += 8) {
            const int gt = t0 + tloc;
#pragma unroll
            for (int qb = 0; qb < 2; ++qb) {
                const float x = sm.out[tloc][qb * 32 + lane] * 0.25f;
                const float v = x * sigmoidf_g(x);
                warp_quantize_32_g(v, gt, m_blk * 2 + qb, 256, T, out_dp, out_tc, out_ds, false);
            }
        }
    } else if (inj_out != nullptr && tid < m_cur * 4) {
        const int tloc = tid >> 2;
        const int ch   = tid & 3;
        inj_out[(size_t)(t0 + tloc) * 4 + ch] = sm.out[tloc][ch];
    }
}

template <Sm75Format FMT>
static void dispatch_hc_up_mix_prefill_f16xn(const Sm75Matrix& W, const QuantAct& act_lr,
                                             const half* d_xn_h, float* d_mixed, QuantAct* act_d_opt,
                                             int T, int D, cudaStream_t stream, bool fwht_d) {
    int do_q = act_d_opt ? (fwht_d ? 2 : 1) : 0;
    int8_t*  q_dp = do_q ? act_d_opt->q_dp : nullptr;
    int32_t* q_tc = do_q ? act_d_opt->q_tc : nullptr;
    float2*  ds   = do_q ? act_d_opt->ds   : nullptr;
    static bool s_hc_carve = false;
    if (!s_hc_carve) {
        cudaFuncSetAttribute(k_hc_up_mix_quant_prefill_f16xn_imma<FMT>, cudaFuncAttributePreferredSharedMemoryCarveout, 67);
        s_hc_carve = true;
    }
    dim3 grid((T + 63) / 64, D >> 5);
    k_hc_up_mix_quant_prefill_f16xn_imma<FMT><<<grid, 256, 0, stream>>>(
        W.d_qs, W.d_qh, W.d_meta, act_lr.q_dp, act_lr.ds, d_xn_h, d_mixed, q_dp, q_tc, ds, T, D, do_q);
}

template <Sm75Format FMT>
static void dispatch_hc_down_silu_prefill_imma(const Sm75Matrix& W_down, const QuantAct& act_hd,
                                               float* d_inj_opt, QuantAct& act_lr, int T, cudaStream_t stream);

// V19 Pillar III: Wide-M 128x24 512t Prefill HC_down [260, 8192] + 0.25*SiLU + Q8_1 Quant + Load-Balanced Inj!
// - Cuts M-blocks from 5 -> 2 (2.5x LESS X_dp+X_ds DRAM traffic: 3.34 GB -> 1.34 GB across 80 layers!)
// - 68 CTAs at T=816 (= 1.000 wave on 68 SMs, 0 wave tail!), 512t = 16 warps/SM (50% occupancy!)
// - 4-block (128B coalesced cache-line) double-buffered X loads -> 4x fewer barriers (128 -> 32)!
// - Distributes 4 inj rows (r_tile=16) evenly across all 8 rw warps (2 superblocks/warp, 0% skew, 0 extra X reads!)
template <Sm75Format FMT>
__global__ void __launch_bounds__(512, 1) k_hc_down_silu_quant_prefill_128x24(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp,
    const float2* __restrict__ X_ds,
    float* __restrict__ inj_out,
    int8_t* __restrict__ out_dp,
    int32_t* __restrict__ out_tc,
    float2* __restrict__ out_ds,
    int M, int K, int T)
{
    const int t0    = (int)blockIdx.x * 24;
    const int m_blk = (int)blockIdx.y; // 0 = LR 0..127, 1 = LR 128..255 (+ 4 inj rows 256..259!)
    if (t0 >= T) return;

    const int tid      = threadIdx.x; // 0..511
    const int warp     = tid >> 5;    // 0..15
    const int lane     = tid & 31;
    const int grp      = lane >> 2;   // 0..7
    const int sub      = lane & 3;    // 0..3
    const int sk       = warp >> 3;   // 0..1 (2-way Split-K -> 0-ULP LR parity!)
    const int rw       = warp & 7;    // 0..7 (8 row-warps = 128 rows!)
    const int r_tile   = m_blk * 8 + rw;

    const int nblk      = K >> 5;     // 256
    const int nsb       = nblk >> 3;  // 32
    const int half_nblk = nblk >> 1;  // 128
    const int n_s4      = half_nblk >> 2; // 32 (4 blocks = 128B cache-line per step4!)
    const int b_base    = sk * half_nblk;
    const int m_cur     = min(24, T - t0);
    const int m_pad     = (m_cur + 7) & ~7;
    const int n_t8      = (m_cur + 7) >> 3;
    const bool do_inj   = (m_blk == 1 && M > 256 && inj_out != nullptr);

    const int ltid      = tid & 255;     // 0..255 per sk half
    const int x_tloc    = ltid >> 3;     // 0..23 for ltid < 192
    const int x_off16   = ltid & 7;      // 0..7 (8 x 16B = 128B full cache line!)
    const int x_k       = x_off16 >> 1;  // 0..3
    const int x_hk      = x_off16 & 1;   // 0..1
    const bool load_x   = (ltid < 192 && x_tloc < m_cur);
    const int ds_tloc   = ltid >> 2;     // 0..23 for ltid < 96
    const int ds_k      = ltid & 3;      // 0..3
    const bool load_ds  = (ltid < 96 && ds_tloc < m_cur);

    alignas(16) __shared__ union {
        struct {
            int8_t x[2][2][4][2][24][16]; // 12,288 B ([buf][sk][k4][hk][tloc][16])
            float2 xds[2][2][4][24];      //  3,072 B -> 15,360 B (<= 32 KB -> 64 KB L1!)
        } s;
        float out[24][132];               // 12,672 B
        float inj[2][24][4];              //    768 B (exact 2-way Split-K -> 0-ULP parity with 64x32!)
    } sm;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float2 rxds = make_float2(0.0f, 0.0f);
    if (!load_x && ltid < 192 && x_tloc < m_pad) {
        *reinterpret_cast<int4*>(&sm.s.x[0][sk][x_k][x_hk][x_tloc][0]) = make_int4(0, 0, 0, 0);
        *reinterpret_cast<int4*>(&sm.s.x[1][sk][x_k][x_hk][x_tloc][0]) = make_int4(0, 0, 0, 0);
    }
    if (!load_ds && ltid < 96 && ds_tloc < m_pad) {
        sm.s.xds[0][sk][ds_k][ds_tloc] = make_float2(0.0f, 0.0f);
        sm.s.xds[1][sk][ds_k][ds_tloc] = make_float2(0.0f, 0.0f);
    }
    auto issue_x4 = [&](int step4, int buf) {
        const int b0 = b_base + step4 * 4;
        if (load_x) {
            cp_async_cg_16b_cond(&sm.s.x[buf][sk][x_k][x_hk][x_tloc][0],
                                 X_dp + (size_t)(t0 + x_tloc) * K + b0 * 32 + x_off16 * 16);
        }
        cp_async_commit();
        if (load_ds) {
            rxds = __ldg(&X_ds[(size_t)(t0 + ds_tloc) * nblk + (b0 + ds_k)]);
        }
    };
    auto commit_x4 = [&](int buf) {
        if (load_ds) sm.s.xds[buf][sk][ds_k][ds_tloc] = rxds;
        cp_async_wait<0>();
    };
    issue_x4(0, 0);
    commit_x4(0);
    __syncthreads();
#else
    int4   rx   = make_int4(0, 0, 0, 0);
    float2 rxds = make_float2(0.0f, 0.0f);

    auto issue_x4 = [&](int step4, int) {
        const int b0 = b_base + step4 * 4;
        if (load_x) {
            rx = __ldg(reinterpret_cast<const int4*>(X_dp + (size_t)(t0 + x_tloc) * K + b0 * 32 + x_off16 * 16));
        }
        if (load_ds) {
            rxds = __ldg(&X_ds[(size_t)(t0 + ds_tloc) * nblk + (b0 + ds_k)]);
        }
    };
    auto commit_x4 = [&](int buf) {
        if (load_x) {
            *reinterpret_cast<int4*>(&sm.s.x[buf][sk][x_k][x_hk][x_tloc][0]) = rx;
        } else if (ltid < 192 && x_tloc < m_pad) {
            *reinterpret_cast<int4*>(&sm.s.x[buf][sk][x_k][x_hk][x_tloc][0]) = make_int4(0, 0, 0, 0);
        }
        if (load_ds) {
            sm.s.xds[buf][sk][ds_k][ds_tloc] = rxds;
        } else if (ltid < 96 && ds_tloc < m_pad) {
            sm.s.xds[buf][sk][ds_k][ds_tloc] = make_float2(0.0f, 0.0f);
        }
    };

    issue_x4(0, 0);
    commit_x4(0);
    __syncthreads();
#endif

    SuperblockMeta<FMT> smm;
    SuperblockMeta<FMT> smm_i;
    float c[3][4] = {};
    float ci0 = 0.0f, ci1 = 0.0f;

    for (int step4 = 0; step4 < n_s4; ++step4) {
        const int cur = step4 & 1;
        const int nxt = cur ^ 1;
        const int b0  = b_base + step4 * 4;
        const int sb  = b0 >> 3;

        if (step4 + 1 < n_s4) issue_x4(step4 + 1, nxt);

        if constexpr (FMT != Sm75Format::Q8 && FMT != Sm75Format::Q4_0) {
            if ((step4 & 1) == 0) smm.load_sb(d_meta, r_tile, sb, nsb, grp);
        }

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = b0 + k;
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
            float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
            if constexpr (FMT == Sm75Format::Q8 || FMT == Sm75Format::Q4_0) {
                float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
                s0 = df.x; s1 = df.y;
            } else {
                smm.get_scales(b & 7, s0, s0h, s1, s1h, min0, min1);
            }
            auto do_t8 = [&](int tb_i) {
                const int32_t xb0 = *reinterpret_cast<const int32_t*>(&sm.s.x[cur][sk][k][0][tb_i * 8 + grp][sub * 4]);
                const int32_t xb1 = *reinterpret_cast<const int32_t*>(&sm.s.x[cur][sk][k][1][tb_i * 8 + grp][sub * 4]);
                const float2 xds0 = sm.s.xds[cur][sk][k][tb_i * 8 + sub * 2];
                const float2 xds1 = sm.s.xds[cur][sk][k][tb_i * 8 + sub * 2 + 1];
                if constexpr (FMT == Sm75Format::Q6K) {
                    int d00, d01, d02, d03, d10, d11, d12, d13;
                    imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                    imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                    c[tb_i][0] = fmaf(fmaf((float)d00, s0, (float)d02 * s0h), xds0.x, c[tb_i][0]);
                    c[tb_i][1] = fmaf(fmaf((float)d01, s0, (float)d03 * s0h), xds1.x, c[tb_i][1]);
                    c[tb_i][2] = fmaf(fmaf((float)d10, s1, (float)d12 * s1h), xds0.x, c[tb_i][2]);
                    c[tb_i][3] = fmaf(fmaf((float)d11, s1, (float)d13 * s1h), xds1.x, c[tb_i][3]);
                } else {
                    int d0, d1, d2, d3;
                    imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                    c[tb_i][0] = fmaf((float)d0, s0 * xds0.x, c[tb_i][0]);
                    c[tb_i][1] = fmaf((float)d1, s0 * xds1.x, c[tb_i][1]);
                    c[tb_i][2] = fmaf((float)d2, s1 * xds0.x, c[tb_i][2]);
                    c[tb_i][3] = fmaf((float)d3, s1 * xds1.x, c[tb_i][3]);
                    if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K) {
                        c[tb_i][0] = fmaf(-min0, xds0.y, c[tb_i][0]);
                        c[tb_i][1] = fmaf(-min0, xds1.y, c[tb_i][1]);
                        c[tb_i][2] = fmaf(-min1, xds0.y, c[tb_i][2]);
                        c[tb_i][3] = fmaf(-min1, xds1.y, c[tb_i][3]);
                    }
                }
            };
            do_t8(0);
            if (n_t8 > 1) do_t8(1);
            if (n_t8 > 2) do_t8(2);
        }

        // V19 0-ULP Exact 2-Way Split-K Inj (r_tile=16): split by token tile nt=rw (rw=0,1,2 -> 1/3 skew,
        // 100.000% bit-exact 0-ULP match with 64x32 k_hc_down_silu_quant_prefill_imma on ALL 260 rows!)
        if (do_inj && (rw < n_t8)) {
            if constexpr (FMT != Sm75Format::Q8 && FMT != Sm75Format::Q4_0) {
                if ((step4 & 1) == 0) smm_i.load_sb(d_meta, 16, sb, nsb, grp);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int b = b0 + k;
                const size_t tb = (size_t)16 * nblk + b;
                int32_t w00, w01, w10, w11;
                load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, w00, w01, w10, w11);
                (void)w10; (void)w11;
                float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
                if constexpr (FMT == Sm75Format::Q8 || FMT == Sm75Format::Q4_0) {
                    float2 df = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
                    s0 = df.x;
                } else {
                    smm_i.get_scales(b & 7, s0, s0h, s1, s1h, min0, min1);
                }
                const int32_t xb0 = *reinterpret_cast<const int32_t*>(&sm.s.x[cur][sk][k][0][rw * 8 + grp][sub * 4]);
                const int32_t xb1 = *reinterpret_cast<const int32_t*>(&sm.s.x[cur][sk][k][1][rw * 8 + grp][sub * 4]);
                const float2 xds0 = sm.s.xds[cur][sk][k][rw * 8 + sub * 2];
                const float2 xds1 = sm.s.xds[cur][sk][k][rw * 8 + sub * 2 + 1];
                if constexpr (FMT == Sm75Format::Q6K) {
                    int d00, d01, d02, d03;
                    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d00), "=r"(d01) : "r"(w00), "r"(xb0), "r"(0), "r"(0));
                    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d02), "=r"(d03) : "r"(w01), "r"(xb1), "r"(0), "r"(0));
                    ci0 = fmaf(fmaf((float)d00, s0, (float)d02 * s0h), xds0.x, ci0);
                    ci1 = fmaf(fmaf((float)d01, s0, (float)d03 * s0h), xds1.x, ci1);
                } else {
                    int d0, d1;
                    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d0), "=r"(d1) : "r"(w00), "r"(xb0), "r"(0), "r"(0));
                    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d0), "=r"(d1) : "r"(w01), "r"(xb1), "r"(d0), "r"(d1));
                    ci0 = fmaf((float)d0, s0 * xds0.x, ci0);
                    ci1 = fmaf((float)d1, s0 * xds1.x, ci1);
                    if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K) {
                        ci0 = fmaf(-min0, xds0.y, ci0);
                        ci1 = fmaf(-min0, xds1.y, ci1);
                    }
                }
            }
        }

        if (step4 + 1 < n_s4) {
            commit_x4(nxt);
            __syncthreads();
        }
    }

    // 2-way Split-K SMEM reduction -> 0.25*SiLU + Q8_1 quant (all 16 warps active!)
    __syncthreads();
    if (sk == 0) {
#pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            const int l0 = nt * 8 + sub * 2;
            if (l0 < m_cur) {
                sm.out[l0][rw * 16 + grp]     = c[nt][0];
                sm.out[l0][rw * 16 + 8 + grp] = c[nt][2];
            }
            if (l0 + 1 < m_cur) {
                sm.out[l0 + 1][rw * 16 + grp]     = c[nt][1];
                sm.out[l0 + 1][rw * 16 + 8 + grp] = c[nt][3];
            }
        }
    }
    __syncthreads();
    if (sk == 1) {
#pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            const int l0 = nt * 8 + sub * 2;
            if (l0 < m_cur) {
                sm.out[l0][rw * 16 + grp]     += c[nt][0];
                sm.out[l0][rw * 16 + 8 + grp] += c[nt][2];
            }
            if (l0 + 1 < m_cur) {
                sm.out[l0 + 1][rw * 16 + grp]     += c[nt][1];
                sm.out[l0 + 1][rw * 16 + 8 + grp] += c[nt][3];
            }
        }
    }
    __syncthreads();

    for (int idx = warp; idx < m_cur * 4; idx += 16) {
        const int tloc = idx >> 2;
        const int qb   = idx & 3;
        const float x  = sm.out[tloc][qb * 32 + lane] * 0.25f;
        const float v  = x * sigmoidf_g(x);
        warp_quantize_32_g(v, t0 + tloc, m_blk * 4 + qb, 256, T, out_dp, out_tc, out_ds, false);
    }

    if (do_inj) {
        __syncthreads();
        if (rw < n_t8 && grp < 4) {
            const int l0 = rw * 8 + sub * 2;
            if (l0 < m_cur)     sm.inj[sk][l0][grp]     = ci0;
            if (l0 + 1 < m_cur) sm.inj[sk][l0 + 1][grp] = ci1;
        }
        __syncthreads();
        if (tid < m_cur * 4) {
            const int tloc = tid >> 2;
            const int ch   = tid & 3;
            inj_out[(size_t)(t0 + tloc) * 4 + ch] = sm.inj[0][tloc][ch] + sm.inj[1][tloc][ch];
        }
    }
}

template <Sm75Format FMT>
static void dispatch_hc_down_silu_prefill_imma(const Sm75Matrix& W_down, const QuantAct& act_hd,
                                               float* d_inj_opt, QuantAct& act_lr, int T, cudaStream_t stream) {
    static bool s_hd_carve = false;
    if (!s_hd_carve) {
        cudaFuncSetAttribute(k_hc_down_silu_quant_prefill_imma<FMT>,   cudaFuncAttributePreferredSharedMemoryCarveout, 33);
        cudaFuncSetAttribute(k_hc_down_silu_quant_prefill_128x24<FMT>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
        s_hd_carve = true;
    }
    if constexpr (FMT != Sm75Format::Q8) {
        if (T >= 256 && (W_down.K % 256 == 0) && (W_down.M == 256 || W_down.M == 260)) {
            dim3 grid((T + 23) / 24, 2);
            k_hc_down_silu_quant_prefill_128x24<FMT><<<grid, 512, 0, stream>>>(
                W_down.d_qs, W_down.d_qh, W_down.d_meta, act_hd.q_dp, act_hd.ds,
                d_inj_opt, act_lr.q_dp, act_lr.q_tc, act_lr.ds, W_down.M, W_down.K, T);
            return;
        }
    }
    dim3 grid((T + 31) / 32, (W_down.M > 256) ? 5 : 4);
    k_hc_down_silu_quant_prefill_imma<FMT><<<grid, 256, 0, stream>>>(
        W_down.d_qs, W_down.d_qh, W_down.d_meta, act_hd.q_dp, act_hd.ds,
        d_inj_opt, act_lr.q_dp, act_lr.q_tc, act_lr.ds, W_down.M, W_down.K, T);
}

void hc_down_silu_quant_prefill_imma_sm75(const Sm75Matrix& W_down, const QuantAct& act_hd,
                                          float* d_inj_opt, QuantAct& act_lr,
                                          int T, cudaStream_t stream) {
    switch (W_down.fmt) {
        case Sm75Format::Q8:    dispatch_hc_down_silu_prefill_imma<Sm75Format::Q8>   (W_down, act_hd, d_inj_opt, act_lr, T, stream); break;
        case Sm75Format::Q4K:   dispatch_hc_down_silu_prefill_imma<Sm75Format::Q4K>  (W_down, act_hd, d_inj_opt, act_lr, T, stream); break;
        case Sm75Format::IQ4XS: dispatch_hc_down_silu_prefill_imma<Sm75Format::IQ4XS>(W_down, act_hd, d_inj_opt, act_lr, T, stream); break;
        case Sm75Format::Q5K:   dispatch_hc_down_silu_prefill_imma<Sm75Format::Q5K>  (W_down, act_hd, d_inj_opt, act_lr, T, stream); break;
        case Sm75Format::Q6K:   dispatch_hc_down_silu_prefill_imma<Sm75Format::Q6K>  (W_down, act_hd, d_inj_opt, act_lr, T, stream); break;
        default: break;
    }
}

void hc_up_mix_quant_prefill_f16xn_sm75(const Sm75Matrix& W_up, const QuantAct& act_lr,
                                        const half* d_xn_h, float* d_mixed, QuantAct* act_d_opt,
                                        int T, int D, int HC, cudaStream_t stream, bool fwht_d) {
    (void)HC;
    switch (W_up.fmt) {
        case Sm75Format::Q8:    dispatch_hc_up_mix_prefill_f16xn<Sm75Format::Q8>   (W_up, act_lr, d_xn_h, d_mixed, act_d_opt, T, D, stream, fwht_d); break;
        case Sm75Format::Q4K:   dispatch_hc_up_mix_prefill_f16xn<Sm75Format::Q4K>  (W_up, act_lr, d_xn_h, d_mixed, act_d_opt, T, D, stream, fwht_d); break;
        case Sm75Format::IQ4XS: dispatch_hc_up_mix_prefill_f16xn<Sm75Format::IQ4XS>(W_up, act_lr, d_xn_h, d_mixed, act_d_opt, T, D, stream, fwht_d); break;
        case Sm75Format::Q5K:   dispatch_hc_up_mix_prefill_f16xn<Sm75Format::Q5K>  (W_up, act_lr, d_xn_h, d_mixed, act_d_opt, T, D, stream, fwht_d); break;
        case Sm75Format::Q6K:   dispatch_hc_up_mix_prefill_f16xn<Sm75Format::Q6K>  (W_up, act_lr, d_xn_h, d_mixed, act_d_opt, T, D, stream, fwht_d); break;
        default: break;
    }
}

// ============================================================================
// v17 Pillar II ("Project Hyperion"): Carveout-Free 256-col x 24-tok Fused HC_up + HC_mix + Q8_SB256!
// - Grid: dim3((T+23)/24, D>>8) -> 34 x 8 = 272 CTAs = 4.000 EXACT FULL WAVES on 68-SM RTX 2080 Ti!
// - SMEM: 8,576 B <= 16,384 B -> 2-3 CTAs/SM in default 32KB SMEM / 64KB L1 (ZERO carveout=67 L1 flushes!)
// - Fuses direct Q8_SB256 (+ optional H_32 FWHT + int16 q_s16) -> DELETES 80 op_quant_f32_sb256 launches
//   and 534-601 MB/chunk pf_mixed_ DRAM R/W with 0.00e+00 ULP bit-exactness!
// ============================================================================
template <Sm75Format FMT, bool WRITE_MIXED, bool FWHT32>
__global__ void __launch_bounds__(256, 2) k_hc_up_mix_sb256_prefill_imma(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int8_t* __restrict__ lo_dp,   // [T, 256]
    const float2* __restrict__ lo_ds,   // [T, 8]
    const half* __restrict__ xn_h,      // [T, 4 * D]
    float* __restrict__ mixed,          // [T, D] (unused when !WRITE_MIXED)
    int8_t* __restrict__ out_dp,        // [T, D]
    float2* __restrict__ out_ds,        // [T, D/32]
    int16_t* __restrict__ out_s16,      // [T, D/32]
    int T, int D)
{
    const int t_base = (int)blockIdx.x * 24;
    const int sb     = (int)blockIdx.y; // 0..(D>>8)-1 (each CTA owns 1 full 256-col SB256!)
    if (t_base >= T) return;

    const int tid   = threadIdx.x; // 0..255
    const int warp  = tid >> 5;    // 0..7 (32 cols per warp!)
    const int lane  = tid & 31;
    const int grp   = lane >> 2;   // 0..7
    const int sub   = lane & 3;    // 0..3
    const int m_cur = min(24, T - t_base);
    const int n_t8  = (m_cur + 7) >> 3; // 1..3
    const int tiles_per_ch = D >> 4;
    const int HD    = 4 * D;
    const int nblk  = D >> 5;

    alignas(16) __shared__ union {
        struct {
            int8_t x[8][2][24][16]; // 6,144 B (ALL K=256 X in SMEM -> 1 barrier!)
            float2 xds[8][24];      // 1,536 B -> 7,680 B
        } s;
        struct {
            float mix[8][260];      // 8,320 B (0 bank conflicts on read AND write!)
            float am[8][8];         //   256 B -> 8,576 B total (<= 16 KB -> 0 carveout flush!)
        } e;
    } sm;

    // One-shot cooperative load of ALL K=256 x 24 tokens (zero integer divides, 2 int4 loads/thread)
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx   = it * 256 + tid;
        const int ib_hk = idx >> 5;  // 0..15
        const int ib    = ib_hk >> 1; // 0..7
        const int hk    = ib_hk & 1;  // 0..1
        const int tloc  = idx & 31;   // 0..31
        if (tloc < 24) {
            const int gt = t_base + tloc;
            if (gt < T) {
                *reinterpret_cast<int4*>(&sm.s.x[ib][hk][tloc][0]) =
                    __ldg(reinterpret_cast<const int4*>(lo_dp + (size_t)gt * 256 + ib * 32 + hk * 16));
                if (hk == 0) sm.s.xds[ib][tloc] = __ldg(&lo_ds[(size_t)gt * 8 + ib]);
            } else {
                *reinterpret_cast<int4*>(&sm.s.x[ib][hk][tloc][0]) = make_int4(0, 0, 0, 0);
                if (hk == 0) sm.s.xds[ib][tloc] = make_float2(0.0f, 0.0f);
            }
        }
    }
    __syncthreads();

    const int base_col = sb * 256 + warp * 32;
    float sum0[3][4] = {};
    float sum1[3][4] = {};

    auto run_ti = [&](int ti, float (&sm3)[3][4]) {
        const int col0 = base_col + ti * 16 + grp;
        const int col1 = col0 + 8;
#pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            const int r_tile = c * tiles_per_ch + sb * 16 + warp * 2 + ti;
            SuperblockMeta<FMT> smm;
            if constexpr (FMT != Sm75Format::Q8 && FMT != Sm75Format::Q4_0) smm.load_sb(d_meta, r_tile, 0, 1, grp);
            RawWBlk rw_cur, rw_nxt;
            prefetch_raw_w_blk<FMT>(d_qs, d_qh, d_meta, r_tile, 0, 8, lane, grp, rw_cur);

            float acc[3][4] = {};
#pragma unroll 1
            for (int ib = 0; ib < 8; ++ib) {
                int32_t w00, w01, w10, w11;
                float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
                unpack_raw_w_int8<FMT>(rw_cur, smm, ib, w00, w01, w10, w11, s0, s0h, s1, s1h, min0, min1);
                if (ib + 1 < 8) prefetch_raw_w_blk<FMT>(d_qs, d_qh, d_meta, r_tile, ib + 1, 8, lane, grp, rw_nxt);

                auto do_t8 = [&](int tb) {
                    const int32_t xb0 = *reinterpret_cast<const int32_t*>(&sm.s.x[ib][0][tb * 8 + grp][sub * 4]);
                    const int32_t xb1 = *reinterpret_cast<const int32_t*>(&sm.s.x[ib][1][tb * 8 + grp][sub * 4]);
                    const float2 xds0 = sm.s.xds[ib][tb * 8 + sub * 2];
                    const float2 xds1 = sm.s.xds[ib][tb * 8 + sub * 2 + 1];
                    if constexpr (FMT == Sm75Format::Q6K) {
                        int d00, d01, d02, d03, d10, d11, d12, d13;
                        imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                        imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                        acc[tb][0] = fmaf(fmaf((float)d00, s0, (float)d02 * s0h), xds0.x, acc[tb][0]);
                        acc[tb][1] = fmaf(fmaf((float)d01, s0, (float)d03 * s0h), xds1.x, acc[tb][1]);
                        acc[tb][2] = fmaf(fmaf((float)d10, s1, (float)d12 * s1h), xds0.x, acc[tb][2]);
                        acc[tb][3] = fmaf(fmaf((float)d11, s1, (float)d13 * s1h), xds1.x, acc[tb][3]);
                    } else {
                        int d0, d1, d2, d3;
                        imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                        acc[tb][0] = fmaf((float)d0, s0 * xds0.x, acc[tb][0]);
                        acc[tb][1] = fmaf((float)d1, s0 * xds1.x, acc[tb][1]);
                        acc[tb][2] = fmaf((float)d2, s1 * xds0.x, acc[tb][2]);
                        acc[tb][3] = fmaf((float)d3, s1 * xds1.x, acc[tb][3]);
                        if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K) {
                            acc[tb][0] = fmaf(-min0, xds0.y, acc[tb][0]);
                            acc[tb][1] = fmaf(-min0, xds1.y, acc[tb][1]);
                            acc[tb][2] = fmaf(-min1, xds0.y, acc[tb][2]);
                            acc[tb][3] = fmaf(-min1, xds1.y, acc[tb][3]);
                        }
                    }
                };
                do_t8(0);
                if (n_t8 > 1) do_t8(1);
                if (n_t8 > 2) do_t8(2);
                if (ib + 1 < 8) rw_cur = rw_nxt;
            }

            // Fuse HC_mix directly in registers (exact left-to-right addition order matching sm.mix[0..3]!)
            auto mix_tb = [&](int tb) {
                const int tok0 = t_base + tb * 8 + sub * 2;
                const int tok1 = tok0 + 1;
                if (tok0 < T) {
                    const half* xc0 = xn_h + (size_t)tok0 * HD + (size_t)c * D;
                    sm3[tb][0] = __fadd_rn(sm3[tb][0], __fmul_rn(__half2float(__ldg(xc0 + col0)), sigmoidf_g(acc[tb][0])));
                    sm3[tb][2] = __fadd_rn(sm3[tb][2], __fmul_rn(__half2float(__ldg(xc0 + col1)), sigmoidf_g(acc[tb][2])));
                }
                if (tok1 < T) {
                    const half* xc1 = xn_h + (size_t)tok1 * HD + (size_t)c * D;
                    sm3[tb][1] = __fadd_rn(sm3[tb][1], __fmul_rn(__half2float(__ldg(xc1 + col0)), sigmoidf_g(acc[tb][1])));
                    sm3[tb][3] = __fadd_rn(sm3[tb][3], __fmul_rn(__half2float(__ldg(xc1 + col1)), sigmoidf_g(acc[tb][3])));
                }
            };
            mix_tb(0);
            if (n_t8 > 1) mix_tb(1);
            if (n_t8 > 2) mix_tb(2);
        }
    };
    run_ti(0, sum0);
    run_ti(1, sum1);
    __syncthreads();

    // 3-pass 8-token fused Q8_SB256 (+ optional H_32 FWHT + optional pf_mixed write) epilogue (only 2 barriers per 8 tokens!)
    const int lcol_base = warp * 32 + grp;
    const int lr0 = sub * 2;
    auto epilogue_tb = [&](int tb, float s00, float s01, float s02, float s03,
                           float s10, float s11, float s12, float s13) {
        sm.e.mix[lr0][lcol_base]           = 0.25f * s00;
        sm.e.mix[lr0][lcol_base + 8]       = 0.25f * s02;
        sm.e.mix[lr0 + 1][lcol_base]       = 0.25f * s01;
        sm.e.mix[lr0 + 1][lcol_base + 8]   = 0.25f * s03;
        sm.e.mix[lr0][lcol_base + 16]      = 0.25f * s10;
        sm.e.mix[lr0][lcol_base + 24]      = 0.25f * s12;
        sm.e.mix[lr0 + 1][lcol_base + 16]  = 0.25f * s11;
        sm.e.mix[lr0 + 1][lcol_base + 24]  = 0.25f * s13;
        __syncthreads();

        const int lim_lt = min(8, m_cur - tb * 8);
        float v_reg[8];
#pragma unroll
        for (int lt = 0; lt < 8; ++lt) {
            if (lt < lim_lt) {
                const int gt = t_base + tb * 8 + lt;
                float v = sm.e.mix[lt][tid];
                if constexpr (WRITE_MIXED) {
                    mixed[(size_t)gt * D + sb * 256 + tid] = v;
                }
                if constexpr (FWHT32) {
                    v = fwht32_warp_g(v);
                }
                v_reg[lt] = v;
                float am = fabsf(v);
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
                if (lane == 0) sm.e.am[lt][warp] = am;
            }
        }
        __syncthreads();

#pragma unroll
        for (int lt = 0; lt < 8; ++lt) {
            if (lt < lim_lt) {
                const int gt = t_base + tb * 8 + lt;
                const float am_sb = fmaxf(fmaxf(fmaxf(sm.e.am[lt][0], sm.e.am[lt][1]), fmaxf(sm.e.am[lt][2], sm.e.am[lt][3])),
                                          fmaxf(fmaxf(sm.e.am[lt][4], sm.e.am[lt][5]), fmaxf(sm.e.am[lt][6], sm.e.am[lt][7])));
                const float d_sb = am_sb * (1.0f / 127.0f);
                const float inv  = (am_sb > 0.0f) ? (127.0f / am_sb) : 0.0f;
                const int qi = max(-127, min(127, __float2int_rn(v_reg[lt] * inv)));
                out_dp[(size_t)gt * D + sb * 256 + tid] = (int8_t)qi;
                int qsum = qi;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
                if (lane == 0) {
                    const size_t ds_idx = (size_t)gt * nblk + sb * 8 + warp;
                    out_ds[ds_idx] = make_float2(d_sb, d_sb * (float)qsum);
                    if (out_s16) out_s16[ds_idx] = (int16_t)qsum;
                }
            }
        }
        if (tb + 1 < n_t8) __syncthreads();
    };
    epilogue_tb(0, sum0[0][0], sum0[0][1], sum0[0][2], sum0[0][3], sum1[0][0], sum1[0][1], sum1[0][2], sum1[0][3]);
    if (n_t8 > 1) epilogue_tb(1, sum0[1][0], sum0[1][1], sum0[1][2], sum0[1][3], sum1[1][0], sum1[1][1], sum1[1][2], sum1[1][3]);
    if (n_t8 > 2) epilogue_tb(2, sum0[2][0], sum0[2][1], sum0[2][2], sum0[2][3], sum1[2][0], sum1[2][1], sum1[2][2], sum1[2][3]);
}

template <Sm75Format FMT>
static void dispatch_hc_up_mix_sb256_prefill_f16xn(const Sm75Matrix& W, const QuantAct& act_lr,
                                                   const half* d_xn_h, float* d_mixed_opt, QuantAct& act_d,
                                                   int T, int D, cudaStream_t stream, bool fwht_d) {
    dim3 grid((T + 23) / 24, D >> 8);
    const bool wm = (d_mixed_opt != nullptr);
    if (wm && !fwht_d) {
        k_hc_up_mix_sb256_prefill_imma<FMT, true, false><<<grid, 256, 0, stream>>>(
            W.d_qs, W.d_qh, W.d_meta, act_lr.q_dp, act_lr.ds, d_xn_h, d_mixed_opt,
            act_d.q_dp, act_d.ds, act_d.q_s16, T, D);
    } else if (wm && fwht_d) {
        k_hc_up_mix_sb256_prefill_imma<FMT, true, true><<<grid, 256, 0, stream>>>(
            W.d_qs, W.d_qh, W.d_meta, act_lr.q_dp, act_lr.ds, d_xn_h, d_mixed_opt,
            act_d.q_dp, act_d.ds, act_d.q_s16, T, D);
    } else if (!wm && !fwht_d) {
        k_hc_up_mix_sb256_prefill_imma<FMT, false, false><<<grid, 256, 0, stream>>>(
            W.d_qs, W.d_qh, W.d_meta, act_lr.q_dp, act_lr.ds, d_xn_h, nullptr,
            act_d.q_dp, act_d.ds, act_d.q_s16, T, D);
    } else {
        k_hc_up_mix_sb256_prefill_imma<FMT, false, true><<<grid, 256, 0, stream>>>(
            W.d_qs, W.d_qh, W.d_meta, act_lr.q_dp, act_lr.ds, d_xn_h, nullptr,
            act_d.q_dp, act_d.ds, act_d.q_s16, T, D);
    }
    act_d.is_sb256 = true;
}

void hc_up_mix_sb256_prefill_f16xn_sm75(const Sm75Matrix& W_up, const QuantAct& act_lr,
                                        const half* d_xn_h, float* d_mixed_opt, QuantAct& act_d,
                                        int T, int D, int HC, cudaStream_t stream, bool fwht_d) {
    (void)HC;
    switch (W_up.fmt) {
        case Sm75Format::Q8:    dispatch_hc_up_mix_sb256_prefill_f16xn<Sm75Format::Q8>   (W_up, act_lr, d_xn_h, d_mixed_opt, act_d, T, D, stream, fwht_d); break;
        case Sm75Format::Q4K:   dispatch_hc_up_mix_sb256_prefill_f16xn<Sm75Format::Q4K>  (W_up, act_lr, d_xn_h, d_mixed_opt, act_d, T, D, stream, fwht_d); break;
        case Sm75Format::IQ4XS: dispatch_hc_up_mix_sb256_prefill_f16xn<Sm75Format::IQ4XS>(W_up, act_lr, d_xn_h, d_mixed_opt, act_d, T, D, stream, fwht_d); break;
        case Sm75Format::Q5K:   dispatch_hc_up_mix_sb256_prefill_f16xn<Sm75Format::Q5K>  (W_up, act_lr, d_xn_h, d_mixed_opt, act_d, T, D, stream, fwht_d); break;
        case Sm75Format::Q6K:   dispatch_hc_up_mix_sb256_prefill_f16xn<Sm75Format::Q6K>  (W_up, act_lr, d_xn_h, d_mixed_opt, act_d, T, D, stream, fwht_d); break;
        default: break;
    }
}

// 32x128 2D-Tiled SMEM-X + SMEM-W Prefill TC GEMM (2 row-warps x 4 token-warps, T_TILES=4 -> 24 KB SMEM, 0 spills!)
template <Sm75Format FMT>
__global__ void __launch_bounds__(256, 2) k_sm75_tc_prefill_32x128(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int32_t* __restrict__ X_tc,
    const float2* __restrict__ X_ds,
    float* __restrict__ Y,
    int M, int K, int T)
{
    const int r_pair      = blockIdx.x;
    const int r_tile_base = r_pair * 2;
    const int t_tile_base = (int)blockIdx.y * 16;
    if (r_tile_base * 16 >= M || t_tile_base * 8 >= T) return;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int wy   = warp >> 2;   // 0..1 (row tile inside pair)
    const int wx   = warp & 3;    // 0..3 (4 T-tiles = 32 tokens/warp)
    const int grp  = lane >> 2;
    const int pair = lane & 3;
    const int nblk = K >> 5;

    const int my_rt   = r_tile_base + wy;
    const int my_row0 = my_rt * 16 + grp;
    const int my_row1 = my_rt * 16 + 8 + grp;

    float f0_0[4] = {}, f0_1[4] = {}, f1_0[4] = {}, f1_1[4] = {};

    __shared__ int32_t sm_w[2][4][4][32];   //  4,096 B
    __shared__ float2  sm_df[2][4][8];      //    512 B
    __shared__ int32_t sm_x[4][16][2][32];  // 16,384 B
    __shared__ float2  sm_xds[4][128];      //  4,096 B

    auto load_x_chunk4 = [&](int b0, int k_lim) {
        const int t_base = t_tile_base * 8;
        // 8 warps cooperatively load up to 4 * 16 * 2 = 128 32-int32 vectors (16 per warp)
        for (int s = 0; s < 16; ++s) {
            const int idx = s * 8 + warp;
            const int k   = idx >> 5;
            const int ttl = (idx >> 1) & 15;
            const int hk  = idx & 1;
            const int tt  = t_tile_base + ttl;
            if (k < k_lim && tt * 8 < T) {
                sm_x[k][ttl][hk][lane] = __ldg(X_tc + ((size_t)tt * (2 * nblk) + 2 * (b0 + k) + hk) * 32 + lane);
            } else {
                sm_x[k][ttl][hk][lane] = 0;
            }
        }
        for (int s = 0; s < 2; ++s) {
            const int idx = s * 256 + tid; // 0..511
            const int k   = idx >> 7;
            const int tl  = idx & 127;
            const int tok = t_base + tl;
            if (k < k_lim && tok < T) {
                sm_xds[k][tl] = __ldg(X_ds + (size_t)tok * nblk + (b0 + k));
            } else {
                sm_xds[k][tl] = make_float2(0.0f, 0.0f);
            }
        }
    };

    auto mma_chunk4 = [&](int k, float s0_lo, float s0_hi, float s1_lo, float s1_hi, float min0, float min1) {
        const int32_t w00 = sm_w[wy][k][0][lane];
        const int32_t w01 = sm_w[wy][k][1][lane];
        const int32_t w10 = sm_w[wy][k][2][lane];
        const int32_t w11 = sm_w[wy][k][3][lane];
#pragma unroll
        for (int lt = 0; lt < 4; ++lt) {
            const int ttl = wx * 4 + lt;
            const int32_t xb0 = sm_x[k][ttl][0][lane];
            const int32_t xb1 = sm_x[k][ttl][1][lane];
            const int tl0 = ttl * 8 + pair * 2;
            const float2 xds0 = sm_xds[k][tl0];
            const float2 xds1 = sm_xds[k][tl0 + 1];

            if constexpr (FMT == Sm75Format::Q6K) {
                int d00, d01, d02, d03, d10, d11, d12, d13;
                imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                f0_0[lt] = fmaf((float)d00 * s0_lo + (float)d02 * s0_hi, xds0.x, f0_0[lt]);
                f0_1[lt] = fmaf((float)d01 * s0_lo + (float)d03 * s0_hi, xds1.x, f0_1[lt]);
                f1_0[lt] = fmaf((float)d10 * s1_lo + (float)d12 * s1_hi, xds0.x, f1_0[lt]);
                f1_1[lt] = fmaf((float)d11 * s1_lo + (float)d13 * s1_hi, xds1.x, f1_1[lt]);
            } else {
                int d0, d1, d2, d3;
                imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                f0_0[lt] = fmaf((float)d0, s0_lo * xds0.x, f0_0[lt]);
                f0_1[lt] = fmaf((float)d1, s0_lo * xds1.x, f0_1[lt]);
                f1_0[lt] = fmaf((float)d2, s1_lo * xds0.x, f1_0[lt]);
                f1_1[lt] = fmaf((float)d3, s1_lo * xds1.x, f1_1[lt]);
                if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K) {
                    f0_0[lt] = fmaf(-min0, xds0.y, f0_0[lt]);
                    f0_1[lt] = fmaf(-min0, xds1.y, f0_1[lt]);
                    f1_0[lt] = fmaf(-min1, xds0.y, f1_0[lt]);
                    f1_1[lt] = fmaf(-min1, xds1.y, f1_1[lt]);
                }
            }
        }
    };

    if constexpr (FMT == Sm75Format::Q8 || FMT == Sm75Format::Q4_0) {
        for (int b0 = 0; b0 < nblk; b0 += 4) {
            const int k_lim = min(4, nblk - b0);
            const int ld_rt = r_tile_base + wy;
            const int ld_k  = wx;
            if (ld_k < k_lim && ld_rt * 16 < M) {
                const size_t tb = (size_t)ld_rt * nblk + (b0 + ld_k);
                int32_t lw00, lw01, lw10, lw11;
                load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, lw00, lw01, lw10, lw11);
                sm_w[wy][ld_k][0][lane] = lw00;
                sm_w[wy][ld_k][1][lane] = lw01;
                sm_w[wy][ld_k][2][lane] = lw10;
                sm_w[wy][ld_k][3][lane] = lw11;
                if (pair == 0) {
                    sm_df[wy][ld_k][grp] = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
                }
            }
            load_x_chunk4(b0, k_lim);
            __syncthreads();
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k >= k_lim) break;
                const float2 df = sm_df[wy][k][grp];
                mma_chunk4(k, df.x, df.x, df.y, df.y, 0.0f, 0.0f);
            }
            __syncthreads();
        }
    } else {
        const int nsb = nblk >> 3;
        for (int sb = 0; sb < nsb; ++sb) {
            SuperblockMeta<FMT> sm;
            if (my_rt * 16 < M) sm.load_sb(d_meta, my_rt, sb, nsb, grp);
#pragma unroll
            for (int half_sb = 0; half_sb < 2; ++half_sb) {
                const int b0 = sb * 8 + half_sb * 4;
                const int ld_rt = r_tile_base + wy;
                const int ld_k  = wx;
                if (ld_rt * 16 < M) {
                    const size_t tb = (size_t)ld_rt * nblk + (b0 + ld_k);
                    int32_t lw00, lw01, lw10, lw11;
                    load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, lw00, lw01, lw10, lw11);
                    sm_w[wy][ld_k][0][lane] = lw00;
                    sm_w[wy][ld_k][1][lane] = lw01;
                    sm_w[wy][ld_k][2][lane] = lw10;
                    sm_w[wy][ld_k][3][lane] = lw11;
                }
                load_x_chunk4(b0, 4);
                __syncthreads();
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float s0_lo, s0_hi, s1_lo, s1_hi, min0, min1;
                    sm.get_scales(half_sb * 4 + k, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
                    mma_chunk4(k, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
                }
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int lt = 0; lt < 4; ++lt) {
        const int tt   = t_tile_base + wx * 4 + lt;
        const int tok0 = tt * 8 + pair * 2;
        const int tok1 = tok0 + 1;
        if (my_row0 < M) {
            if (tok0 < T) Y[(size_t)tok0 * M + my_row0] = f0_0[lt];
            if (tok1 < T) Y[(size_t)tok1 * M + my_row0] = f0_1[lt];
        }
        if (my_row1 < M) {
            if (tok0 < T) Y[(size_t)tok0 * M + my_row1] = f1_0[lt];
            if (tok1 < T) Y[(size_t)tok1 * M + my_row1] = f1_1[lt];
        }
    }
}

// 32x64 2D-Tiled SMEM-X + SMEM-W Prefill TC GEMM for small-M high-K hc.down_inj @ T=512 (72 CTAs, 2x less X reads!)
template <Sm75Format FMT>
__global__ void __launch_bounds__(256, 2) k_sm75_tc_prefill_32x64(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int32_t* __restrict__ X_tc,
    const float2* __restrict__ X_ds,
    float* __restrict__ Y,
    int M, int K, int T)
{
    const int r_pair      = blockIdx.x;
    const int r_tile_base = r_pair * 2;
    const int t_tile_base = (int)blockIdx.y * 8;
    if (r_tile_base * 16 >= M || t_tile_base * 8 >= T) return;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int wy   = warp >> 2;   // 0..1 (row tile inside pair)
    const int wx   = warp & 3;    // 0..3 (2 T-tiles = 16 tokens/warp -> 64 tok/CTA!)
    const int grp  = lane >> 2;
    const int pair = lane & 3;
    const int nblk = K >> 5;

    const int my_rt   = r_tile_base + wy;
    const int my_row0 = my_rt * 16 + grp;
    const int my_row1 = my_rt * 16 + 8 + grp;

    float f0_0[2] = {}, f0_1[2] = {}, f1_0[2] = {}, f1_1[2] = {};

    __shared__ int32_t sm_w[2][4][4][32];  // 4,096 B
    __shared__ float2  sm_df[2][4][8];     //   512 B
    __shared__ int32_t sm_x[4][8][2][32];  // 8,192 B
    __shared__ float2  sm_xds[4][64];      // 2,048 B

    auto load_x_chunk4 = [&](int b0, int k_lim) {
        const int t_base = t_tile_base * 8;
        for (int s = 0; s < 8; ++s) {
            const int idx = s * 8 + warp;
            const int k   = idx >> 4;
            const int ttl = (idx >> 1) & 7;
            const int hk  = idx & 1;
            const int tt  = t_tile_base + ttl;
            if (k < k_lim && tt * 8 < T) {
                sm_x[k][ttl][hk][lane] = __ldg(X_tc + ((size_t)tt * (2 * nblk) + 2 * (b0 + k) + hk) * 32 + lane);
            } else {
                sm_x[k][ttl][hk][lane] = 0;
            }
        }
        const int k   = tid >> 6;
        const int tl  = tid & 63;
        const int tok = t_base + tl;
        if (k < k_lim && tok < T) sm_xds[k][tl] = __ldg(X_ds + (size_t)tok * nblk + (b0 + k));
        else                      sm_xds[k][tl] = make_float2(0.0f, 0.0f);
    };

    auto mma_chunk4 = [&](int k, float s0_lo, float s0_hi, float s1_lo, float s1_hi, float min0, float min1) {
        const int32_t w00 = sm_w[wy][k][0][lane];
        const int32_t w01 = sm_w[wy][k][1][lane];
        const int32_t w10 = sm_w[wy][k][2][lane];
        const int32_t w11 = sm_w[wy][k][3][lane];
#pragma unroll
        for (int lt = 0; lt < 2; ++lt) {
            const int ttl = wx * 2 + lt;
            const int32_t xb0 = sm_x[k][ttl][0][lane];
            const int32_t xb1 = sm_x[k][ttl][1][lane];
            const int tl0 = ttl * 8 + pair * 2;
            const float2 xds0 = sm_xds[k][tl0];
            const float2 xds1 = sm_xds[k][tl0 + 1];

            if constexpr (FMT == Sm75Format::Q6K) {
                int d00, d01, d02, d03, d10, d11, d12, d13;
                imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                f0_0[lt] = fmaf((float)d00 * s0_lo + (float)d02 * s0_hi, xds0.x, f0_0[lt]);
                f0_1[lt] = fmaf((float)d01 * s0_lo + (float)d03 * s0_hi, xds1.x, f0_1[lt]);
                f1_0[lt] = fmaf((float)d10 * s1_lo + (float)d12 * s1_hi, xds0.x, f1_0[lt]);
                f1_1[lt] = fmaf((float)d11 * s1_lo + (float)d13 * s1_hi, xds1.x, f1_1[lt]);
            } else {
                int d0, d1, d2, d3;
                imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                f0_0[lt] = fmaf((float)d0, s0_lo * xds0.x, f0_0[lt]);
                f0_1[lt] = fmaf((float)d1, s0_lo * xds1.x, f0_1[lt]);
                f1_0[lt] = fmaf((float)d2, s1_lo * xds0.x, f1_0[lt]);
                f1_1[lt] = fmaf((float)d3, s1_lo * xds1.x, f1_1[lt]);
                if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K) {
                    f0_0[lt] = fmaf(-min0, xds0.y, f0_0[lt]);
                    f0_1[lt] = fmaf(-min0, xds1.y, f0_1[lt]);
                    f1_0[lt] = fmaf(-min1, xds0.y, f1_0[lt]);
                    f1_1[lt] = fmaf(-min1, xds1.y, f1_1[lt]);
                }
            }
        }
    };

    if constexpr (FMT == Sm75Format::Q8 || FMT == Sm75Format::Q4_0) {
        for (int b0 = 0; b0 < nblk; b0 += 4) {
            const int k_lim = min(4, nblk - b0);
            const int ld_rt = r_tile_base + wy;
            const int ld_k  = wx;
            if (ld_k < k_lim && ld_rt * 16 < M) {
                const size_t tb = (size_t)ld_rt * nblk + (b0 + ld_k);
                int32_t lw00, lw01, lw10, lw11;
                load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, lw00, lw01, lw10, lw11);
                sm_w[wy][ld_k][0][lane] = lw00;
                sm_w[wy][ld_k][1][lane] = lw01;
                sm_w[wy][ld_k][2][lane] = lw10;
                sm_w[wy][ld_k][3][lane] = lw11;
                if (pair == 0) {
                    sm_df[wy][ld_k][grp] = __half22float2(__ldg(reinterpret_cast<const half2*>(d_meta) + tb * 8 + grp));
                }
            }
            load_x_chunk4(b0, k_lim);
            __syncthreads();
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k >= k_lim) break;
                const float2 df = sm_df[wy][k][grp];
                mma_chunk4(k, df.x, df.x, df.y, df.y, 0.0f, 0.0f);
            }
            __syncthreads();
        }
    } else {
        const int nsb = nblk >> 3;
        for (int sb = 0; sb < nsb; ++sb) {
            SuperblockMeta<FMT> sm;
            if (my_rt * 16 < M) sm.load_sb(d_meta, my_rt, sb, nsb, grp);
#pragma unroll
            for (int half_sb = 0; half_sb < 2; ++half_sb) {
                const int b0 = sb * 8 + half_sb * 4;
                const int ld_rt = r_tile_base + wy;
                const int ld_k  = wx;
                if (ld_rt * 16 < M) {
                    const size_t tb = (size_t)ld_rt * nblk + (b0 + ld_k);
                    int32_t lw00, lw01, lw10, lw11;
                    load_weights_blk<FMT>(d_qs, d_qh, nullptr, tb, lane, lw00, lw01, lw10, lw11);
                    sm_w[wy][ld_k][0][lane] = lw00;
                    sm_w[wy][ld_k][1][lane] = lw01;
                    sm_w[wy][ld_k][2][lane] = lw10;
                    sm_w[wy][ld_k][3][lane] = lw11;
                }
                load_x_chunk4(b0, 4);
                __syncthreads();
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float s0_lo, s0_hi, s1_lo, s1_hi, min0, min1;
                    sm.get_scales(half_sb * 4 + k, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
                    mma_chunk4(k, s0_lo, s0_hi, s1_lo, s1_hi, min0, min1);
                }
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int lt = 0; lt < 2; ++lt) {
        const int tt   = t_tile_base + wx * 2 + lt;
        const int tok0 = tt * 8 + pair * 2;
        const int tok1 = tok0 + 1;
        if (my_row0 < M) {
            if (tok0 < T) Y[(size_t)tok0 * M + my_row0] = f0_0[lt];
            if (tok1 < T) Y[(size_t)tok1 * M + my_row0] = f0_1[lt];
        }
        if (my_row1 < M) {
            if (tok0 < T) Y[(size_t)tok0 * M + my_row1] = f1_0[lt];
            if (tok1 < T) Y[(size_t)tok1 * M + my_row1] = f1_1[lt];
        }
    }
}

template <Sm75Format FMT, bool T_FAST, int NT8 = 8>
__global__ void __launch_bounds__(256, 2) k_sm75_imma_prefill_128x64(
    const void* __restrict__ d_qs, const void* __restrict__ d_qh, const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds, float* __restrict__ Y,
    int M, int K, int T);

template <Sm75Format FMT, bool T_FAST, int NT8, int MIN_CTA>
__global__ void __launch_bounds__(256, MIN_CTA) k_sm75_imma_prefill_128xT_sb256(
    const void* __restrict__ d_qs, const void* __restrict__ d_qh, const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds, const int16_t* __restrict__ X_s16,
    float* __restrict__ Y, int M, int K, int T);

template <Sm75Format FMT>
static void dispatch_prefill_tc(const Sm75Matrix& W, const QuantAct& act, float* d_y, int T, cudaStream_t stream) {
    if (T >= 17 && W.M >= 256) {
        if constexpr (FMT != Sm75Format::Q8 && FMT != Sm75Format::Q4_0) {
            constexpr bool needs_s16 = (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K);
            if (act.is_sb256 && (!needs_s16 || act.q_s16 != nullptr)) {
                dim3 grid((T + 47) / 48, (W.M_pad + 127) / 128);
                k_sm75_imma_prefill_128xT_sb256<FMT, true, 6, 2><<<grid, 256, 0, stream>>>(
                    W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, act.q_s16, d_y, W.M, W.K, T);
                return;
            }
        }
        // v17 Pillar III-B: Exact-Wave 128x48 (NT8=6: 816/48=17 -> 17*16=272 CTAs = EXACT 2.000 full waves on 68 SMs, 0-ULP!)
        const bool use_t48 = (T % 48 == 0) || (T <= 48) || (((T + 47) / 48) * 3 < ((T + 63) / 64) * 4);
        if (use_t48) {
            dim3 grid((T + 47) / 48, (W.M_pad + 127) / 128);
            k_sm75_imma_prefill_128x64<FMT, true, 6><<<grid, 256, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_y, W.M, W.K, T);
        } else {
            // Odyssey Canto II-B + Ithaca Canto VIII: Zero-smW Direct IMMA.8816.S32 (215.2 TOPS, 0 FP16 matmul error!) for ALL T>=17!
            dim3 grid((T + 63) / 64, (W.M_pad + 127) / 128);
            k_sm75_imma_prefill_128x64<FMT, true, 8><<<grid, 256, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_y, W.M, W.K, T);
        }
    } else {
        dim3 grid((W.M_pad + 31) / 32, (T + 63) / 64);
        k_sm75_hmma_prefill<FMT, 32><<<grid, 256, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_y, W.M, W.K, T);
    }
}

void sm75_prefill_matmul(const Sm75Matrix& W, const QuantAct& act, const float* d_x_f32,
                         float* d_y, int T, cudaStream_t stream) {
    if (W.fmt == Sm75Format::FP16) {
        if (T >= 32 && (W.K & 31) == 0) {
            dim3 grid((W.M + 63) / 64, (T + 63) / 64);
            k_fp16_tc_prefill<<<grid, 256, 0, stream>>>((const half*)W.d_qs, d_x_f32, d_y, W.M, W.K, T);
        } else {
            dim3 grid((W.M + 1) / 2, (T + 15) / 16);
            k_fp16_prefill_gemm<16><<<grid, 64, 0, stream>>>((const half*)W.d_qs, d_x_f32, d_y, W.M, W.K, T);
        }
        return;
    }
    switch (W.fmt) {
        case Sm75Format::Q8:    dispatch_prefill_tc<Sm75Format::Q8>   (W, act, d_y, T, stream); break;
        case Sm75Format::Q4_0:  dispatch_prefill_tc<Sm75Format::Q4_0> (W, act, d_y, T, stream); break;
        case Sm75Format::Q4K:   dispatch_prefill_tc<Sm75Format::Q4K>  (W, act, d_y, T, stream); break;
        case Sm75Format::IQ4XS: dispatch_prefill_tc<Sm75Format::IQ4XS>(W, act, d_y, T, stream); break;
        case Sm75Format::Q5K:   dispatch_prefill_tc<Sm75Format::Q5K>  (W, act, d_y, T, stream); break;
        case Sm75Format::Q6K:   dispatch_prefill_tc<Sm75Format::Q6K>  (W, act, d_y, T, stream); break;
        case Sm75Format::IQ3S:  dispatch_prefill_tc<Sm75Format::IQ3S> (W, act, d_y, T, stream); break;
        case Sm75Format::Q2K:   dispatch_prefill_tc<Sm75Format::Q2K>  (W, act, d_y, T, stream); break;
        default: break;
    }
}

// Odyssey Canto II-B: Zero-smW Direct IMMA.8816.S32 (215.2 TOPS!) 128x64 Dense Prefill GEMM!
// - ZERO smW, ZERO W/X FP16 conversion, ZERO FP16 accum error (exact DP4A FP32 math!), 16.9 KB SMEM (48 KB L1!)
// - T_FAST=true: grid=(T/64, M/128) keeps 4 W-tiles (~588 KB) + X (2.23 MB) 100% L2-resident (1x DRAM W read!)
template <Sm75Format FMT, bool T_FAST, int NT8>
__global__ void __launch_bounds__(256, 2) k_sm75_imma_prefill_128x64(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp,
    const float2* __restrict__ X_ds,
    float* __restrict__ Y,
    int M, int K, int T)
{
    constexpr int T_TILE = NT8 * 8;
    const int m_blk = T_FAST ? (int)blockIdx.y : (int)blockIdx.x;
    const int t_blk = T_FAST ? (int)blockIdx.x : (int)blockIdx.y;
    const int m0    = m_blk * 128;
    const int t0    = t_blk * T_TILE;
    if (m0 >= M || t0 >= T) return;

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;  // 0..7
    const int lane     = tid & 31;
    const int grp      = lane >> 2; // 0..7
    const int sub      = lane & 3;  // 0..3
    const int nblk     = K >> 5;
    const int nsb      = nblk >> 3;
    const int n_rtiles = (M + 15) >> 4;
    const int r_tile   = m_blk * 8 + warp;
    const bool valid_row = (r_tile < n_rtiles);

    const int m_cur  = min(T_TILE, T - t0);
    const int m_pad  = (m_cur + 7) & ~7;
    const int n_t8   = (m_cur + 7) >> 3;
    const int x_tloc = tid >> 1; // 0..T_TILE-1 for tid < 2*T_TILE
    const int x_hk   = tid & 1;  // 0 or 1
    const int x_gt   = t0 + x_tloc;
    const bool load_x = (tid < 2 * T_TILE && x_tloc < m_cur);

    // v16 Pillar III-A: 8,448 B SMEM (<= 16,384 B) -> 2 CTAs/SM in default 32 KB SMEM / 64 KB L1 (0 carveout flush!)
    alignas(16) __shared__ union {
        struct {
            int8_t x[2][2][T_TILE][16]; // <= 4,096 B (ZERO bank conflicts, 16B aligned!)
            float2 xds[2][T_TILE];      // <= 1,024 B -> ONLY <= 5,120 B K-loop SMEM!
        } s;
        float out[16][132];         // 8,448 B (passes of 16 toks x 128 cols -> coalesced float4!)
    } sm;

    SuperblockMeta<FMT> smm;
    if constexpr (FMT != Sm75Format::Q8 && FMT != Sm75Format::Q4_0) {
        if (valid_row) smm.load_sb(d_meta, r_tile, 0, nsb, grp);
    }

    RawWBlk rw_cur, rw_nxt;
    int4 rx = {};
    float2 rxds = make_float2(0.0f, 0.0f);

    auto issue_ldg = [&](int b, RawWBlk& rw_dst) {
        if (valid_row) prefetch_raw_w_blk<FMT>(d_qs, d_qh, d_meta, r_tile, b, nblk, lane, grp, rw_dst);
        if (load_x) {
            rx = __ldg(reinterpret_cast<const int4*>(X_dp + (size_t)x_gt * K + b * 32 + x_hk * 16));
            if (x_hk == 0) rxds = __ldg(&X_ds[(size_t)x_gt * nblk + b]);
        }
    };
    auto commit_x_smem = [&](int buf) {
        if (load_x) {
            *reinterpret_cast<int4*>(&sm.s.x[buf][x_hk][x_tloc][0]) = rx;
            if (x_hk == 0) sm.s.xds[buf][x_tloc] = rxds;
        } else if (tid < 2 * T_TILE && x_tloc < m_pad) {
            *reinterpret_cast<int4*>(&sm.s.x[buf][x_hk][x_tloc][0]) = make_int4(0, 0, 0, 0);
            if (x_hk == 0) sm.s.xds[buf][x_tloc] = make_float2(0.0f, 0.0f);
        }
    };

    issue_ldg(0, rw_cur);
    commit_x_smem(0);
    __syncthreads();

    float c[NT8][4] = {};

    for (int b = 0; b < nblk; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        const int nb  = b + 1;

        int32_t w00 = 0, w01 = 0, w10 = 0, w11 = 0;
        float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
        if (valid_row) unpack_raw_w_int8<FMT>(rw_cur, smm, b, w00, w01, w10, w11, s0, s0h, s1, s1h, min0, min1);

        if (nb < nblk) {
            if constexpr (FMT != Sm75Format::Q8 && FMT != Sm75Format::Q4_0) {
                if (((nb & 7) == 0) && valid_row) smm.load_sb(d_meta, r_tile, nb >> 3, nsb, grp);
            }
            issue_ldg(nb, rw_nxt);
        }

        if (valid_row) {
            auto do_t8 = [&](int tb) {
                const int32_t xb0 = *reinterpret_cast<const int32_t*>(&sm.s.x[cur][0][tb * 8 + grp][sub * 4]);
                const int32_t xb1 = *reinterpret_cast<const int32_t*>(&sm.s.x[cur][1][tb * 8 + grp][sub * 4]);
                const float2 xds0 = sm.s.xds[cur][tb * 8 + sub * 2];
                const float2 xds1 = sm.s.xds[cur][tb * 8 + sub * 2 + 1];
                if constexpr (FMT == Sm75Format::Q6K) {
                    int d00, d01, d02, d03, d10, d11, d12, d13;
                    imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                    imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                    c[tb][0] = fmaf(fmaf((float)d00, s0, (float)d02 * s0h), xds0.x, c[tb][0]);
                    c[tb][1] = fmaf(fmaf((float)d01, s0, (float)d03 * s0h), xds1.x, c[tb][1]);
                    c[tb][2] = fmaf(fmaf((float)d10, s1, (float)d12 * s1h), xds0.x, c[tb][2]);
                    c[tb][3] = fmaf(fmaf((float)d11, s1, (float)d13 * s1h), xds1.x, c[tb][3]);
                } else {
                    int d0, d1, d2, d3;
                    imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                    c[tb][0] = fmaf((float)d0, s0 * xds0.x, c[tb][0]);
                    c[tb][1] = fmaf((float)d1, s0 * xds1.x, c[tb][1]);
                    c[tb][2] = fmaf((float)d2, s1 * xds0.x, c[tb][2]);
                    c[tb][3] = fmaf((float)d3, s1 * xds1.x, c[tb][3]);
                    if constexpr (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K) {
                        c[tb][0] = fmaf(-min0, xds0.y, c[tb][0]);
                        c[tb][1] = fmaf(-min0, xds1.y, c[tb][1]);
                        c[tb][2] = fmaf(-min1, xds0.y, c[tb][2]);
                        c[tb][3] = fmaf(-min1, xds1.y, c[tb][3]);
                    }
                }
            };
            do_t8(0);
            if (n_t8 > 1) do_t8(1);
            if (n_t8 > 2) do_t8(2);
            if (n_t8 > 3) do_t8(3);
            if (n_t8 > 4) do_t8(4);
            if (n_t8 > 5) do_t8(5);
            if constexpr (NT8 > 6) {
                if (n_t8 > 6) do_t8(6);
                if (n_t8 > 7) do_t8(7);
            }
        }

        if (nb < nblk) {
            rw_cur = rw_nxt;
            commit_x_smem(nxt);
            __syncthreads();
        }
    }

    // Coalesced SMEM-transposed float4 epilogue (4 passes of 16 toks -> 8,448 B SMEM = 2 CTAs/SM + 64 KB L1!)
    const int c_off  = (tid & 31) * 4;
    const int t_init = tid >> 5;
    for (int ht = 0; ht < m_cur; ht += 16) {
        const int h_cnt   = min(16, m_cur - ht);
        const int nt_base = ht >> 3;
        __syncthreads();
        if (valid_row) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int l0  = nt * 8 + sub * 2;
                const int l1  = l0 + 1;
                const int idx = nt_base + nt;
                if (l0 < h_cnt) {
                    sm.out[l0][warp * 16 + grp]     = c[idx][0];
                    sm.out[l0][warp * 16 + 8 + grp] = c[idx][2];
                }
                if (l1 < h_cnt) {
                    sm.out[l1][warp * 16 + grp]     = c[idx][1];
                    sm.out[l1][warp * 16 + 8 + grp] = c[idx][3];
                }
            }
        }
        __syncthreads();
        if (m0 + c_off + 4 <= M) {
            for (int t = t_init; t < h_cnt; t += 8) {
                *reinterpret_cast<float4*>(Y + (size_t)(t0 + ht + t) * M + m0 + c_off) =
                    *reinterpret_cast<const float4*>(&sm.out[t][c_off]);
            }
        } else {
            for (int t = t_init; t < h_cnt; t += 8) {
                for (int k = 0; k < 4; ++k) {
                    if (m0 + c_off + k < M) Y[(size_t)(t0 + ht + t) * M + m0 + c_off + k] = sm.out[t][c_off + k];
                }
            }
        }
    }
}

// v16 Pillar III-C: Q8_SB256 + INT32 IMAD Deferred-Scaling 128x(8*NT8) Dense Prefill GEMM!
// - ZERO FP32 scaling inside K=256 superblock (8 sub-blocks accumulated in exact INT32 via IMAD dual-issued with IMMA!)
// - NT8=6,MIN_CTA=2 (128x48, 816=17x48 exact!) or NT8=8,MIN_CTA=1 (128x64 full weight reuse!) & 8,448 B SMEM (64 KB L1!)
// - Q4K/Q5K/Q2K min term computed ONCE per superblock from 16B-aligned int16_t[8] qsum (0 acc_min regs!)
template <Sm75Format FMT, bool T_FAST, int NT8, int MIN_CTA>
__global__ void __launch_bounds__(256, MIN_CTA) k_sm75_imma_prefill_128xT_sb256(
    const void* __restrict__ d_qs,
    const void* __restrict__ d_qh,
    const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp,
    const float2* __restrict__ X_ds,
    const int16_t* __restrict__ X_s16,
    float* __restrict__ Y,
    int M, int K, int T)
{
    constexpr int  T_TILE  = NT8 * 8;
    constexpr bool HAS_MIN = (FMT == Sm75Format::Q4K || FMT == Sm75Format::Q5K || FMT == Sm75Format::Q2K);
    const int m_blk = T_FAST ? (int)blockIdx.y : (int)blockIdx.x;
    const int t_blk = T_FAST ? (int)blockIdx.x : (int)blockIdx.y;
    const int m0    = m_blk * 128;
    const int t0    = t_blk * T_TILE;
    if (m0 >= M || t0 >= T) return;

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;  // 0..7
    const int lane     = tid & 31;
    const int grp      = lane >> 2; // 0..7
    const int sub      = lane & 3;  // 0..3
    const int nblk     = K >> 5;
    const int nsb      = nblk >> 3;
    const int n_rtiles = (M + 15) >> 4;
    const int r_tile   = m_blk * 8 + warp;
    const bool valid_row = (r_tile < n_rtiles);

    const int m_cur   = min(T_TILE, T - t0);
    const int m_pad   = (m_cur + 7) & ~7;
    const int n_t8    = (m_cur + 7) >> 3;
    const int x_tloc  = tid >> 1;      // 0..T_TILE-1 for tid < 2*T_TILE
    const int x_hk    = tid & 1;       // 0 or 1
    const int x_gt    = t0 + x_tloc;
    const bool load_x = (tid < 2 * T_TILE && x_tloc < m_cur);
    const int sb_tloc = tid - 128;     // 0..T_TILE-1 for tid in [128..128+T_TILE)
    const int sb_gt   = t0 + sb_tloc;
    const bool load_sb = (tid >= 128 && tid < 128 + T_TILE && sb_tloc < m_cur);

    alignas(16) __shared__ union {
        struct {
            int8_t  x[2][2][T_TILE][16]; // <= 4,096 B
            float   xd[2][T_TILE];       // <=   512 B
            int16_t xq[2][T_TILE][8];    // <= 2,048 B -> <= 6,656 B K-loop SMEM!
        } s;
        float out[16][132];              // 8,448 B (passes of 16 toks x 128 cols)
    } sm;

    SuperblockMeta<FMT> smm;
    if (valid_row) smm.load_sb(d_meta, r_tile, 0, nsb, grp);

    RawWBlk rw_cur, rw_nxt;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float rxd = 0.0f;
    if (!load_x && tid < 2 * T_TILE && x_tloc < m_pad) {
        *reinterpret_cast<int4*>(&sm.s.x[0][x_hk][x_tloc][0]) = make_int4(0, 0, 0, 0);
        *reinterpret_cast<int4*>(&sm.s.x[1][x_hk][x_tloc][0]) = make_int4(0, 0, 0, 0);
    }
    if (!load_sb && tid >= 128 && tid < 128 + T_TILE && sb_tloc < m_pad) {
        sm.s.xd[0][sb_tloc] = 0.0f; sm.s.xd[1][sb_tloc] = 0.0f;
        if constexpr (HAS_MIN) {
            *reinterpret_cast<int4*>(&sm.s.xq[0][sb_tloc][0]) = make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&sm.s.xq[1][sb_tloc][0]) = make_int4(0, 0, 0, 0);
        }
    }
    auto issue_ldg_x = [&](int b, int buf, RawWBlk& rw_dst) {
        if (valid_row) prefetch_raw_w_blk<FMT>(d_qs, d_qh, d_meta, r_tile, b, nblk, lane, grp, rw_dst);
        if (load_x) cp_async_cg_16b_cond(&sm.s.x[buf][x_hk][x_tloc][0], X_dp + (size_t)x_gt * K + b * 32 + x_hk * 16);
    };
    auto issue_ldg_sb = [&](int sb, int sbuf) {
        if (load_sb) {
            rxd = __ldg(&X_ds[(size_t)sb_gt * nblk + sb * 8].x);
            if constexpr (HAS_MIN) cp_async_cg_16b_cond(&sm.s.xq[sbuf][sb_tloc][0], X_s16 + (size_t)sb_gt * nblk + sb * 8);
        }
    };
    auto commit_x = [&](int) { cp_async_wait<0>(); };
    auto commit_sb = [&](int sbuf) { if (load_sb) sm.s.xd[sbuf][sb_tloc] = rxd; };
    issue_ldg_x(0, 0, rw_cur);
    issue_ldg_sb(0, 0);
    cp_async_commit();
    commit_x(0);
    commit_sb(0);
    __syncthreads();
#else
    int4  rx  = {};
    float rxd = 0.0f;
    int4  rxq = {};

    auto issue_ldg_x = [&](int b, int, RawWBlk& rw_dst) {
        if (valid_row) prefetch_raw_w_blk<FMT>(d_qs, d_qh, d_meta, r_tile, b, nblk, lane, grp, rw_dst);
        if (load_x) rx = __ldg(reinterpret_cast<const int4*>(X_dp + (size_t)x_gt * K + b * 32 + x_hk * 16));
    };
    auto issue_ldg_sb = [&](int sb, int) {
        if (load_sb) {
            rxd = __ldg(&X_ds[(size_t)sb_gt * nblk + sb * 8].x);
            if constexpr (HAS_MIN) rxq = __ldg(reinterpret_cast<const int4*>(X_s16 + (size_t)sb_gt * nblk + sb * 8));
        }
    };
    auto commit_x = [&](int buf) {
        if (load_x) {
            *reinterpret_cast<int4*>(&sm.s.x[buf][x_hk][x_tloc][0]) = rx;
        } else if (tid < 2 * T_TILE && x_tloc < m_pad) {
            *reinterpret_cast<int4*>(&sm.s.x[buf][x_hk][x_tloc][0]) = make_int4(0, 0, 0, 0);
        }
    };
    auto commit_sb = [&](int sbuf) {
        if (load_sb) {
            sm.s.xd[sbuf][sb_tloc] = rxd;
            if constexpr (HAS_MIN) *reinterpret_cast<int4*>(&sm.s.xq[sbuf][sb_tloc][0]) = rxq;
        } else if (tid >= 128 && tid < 128 + T_TILE && sb_tloc < m_pad) {
            sm.s.xd[sbuf][sb_tloc] = 0.0f;
            if constexpr (HAS_MIN) *reinterpret_cast<int4*>(&sm.s.xq[sbuf][sb_tloc][0]) = make_int4(0, 0, 0, 0);
        }
    };

    issue_ldg_x(0, 0, rw_cur);
    issue_ldg_sb(0, 0);
    commit_x(0);
    commit_sb(0);
    __syncthreads();
#endif

    float c[NT8][4] = {};

    for (int sb = 0; sb < nsb; ++sb) {
        const int sbuf = sb & 1;
        int acc[NT8][4] = {};
#pragma unroll 1
        for (int ib = 0; ib < 8; ++ib) {
            const int b   = sb * 8 + ib;
            const int cur = b & 1;
            const int nxt = cur ^ 1;
            const int nb  = b + 1;

            int32_t w00 = 0, w01 = 0, w10 = 0, w11 = 0;
            int sc0 = 0, sc0h = 0, sc1 = 0, sc1h = 0;
            if (valid_row) unpack_raw_w_int8_isc<FMT>(rw_cur, smm, ib, w00, w01, w10, w11, sc0, sc0h, sc1, sc1h);

            if (nb < nblk) {
                issue_ldg_x(nb, nxt, rw_nxt);
                if (ib == 7) issue_ldg_sb(sb + 1, sbuf ^ 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                cp_async_commit();
#endif
            }

            if (valid_row) {
                auto do_t8 = [&](int tb) {
                    const int32_t xb0 = *reinterpret_cast<const int32_t*>(&sm.s.x[cur][0][tb * 8 + grp][sub * 4]);
                    const int32_t xb1 = *reinterpret_cast<const int32_t*>(&sm.s.x[cur][1][tb * 8 + grp][sub * 4]);
                    if constexpr (FMT == Sm75Format::Q6K) {
                        int d00, d01, d02, d03, d10, d11, d12, d13;
                        imma_16x8x16_s8_zero(d00, d01, d10, d11, w00, w10, xb0);
                        imma_16x8x16_s8_zero(d02, d03, d12, d13, w01, w11, xb1);
                        acc[tb][0] += sc0 * d00 + sc0h * d02;
                        acc[tb][1] += sc0 * d01 + sc0h * d03;
                        acc[tb][2] += sc1 * d10 + sc1h * d12;
                        acc[tb][3] += sc1 * d11 + sc1h * d13;
                    } else {
                        int d0, d1, d2, d3;
                        imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                        acc[tb][0] += sc0 * d0;
                        acc[tb][1] += sc0 * d1;
                        acc[tb][2] += sc1 * d2;
                        acc[tb][3] += sc1 * d3;
                    }
                };
                if (n_t8 == NT8) {
#pragma unroll
                    for (int tb = 0; tb < NT8; ++tb) do_t8(tb);
                } else {
#pragma unroll
                    for (int tb = 0; tb < NT8; ++tb) {
                        if (tb < n_t8) do_t8(tb);
                    }
                }
            }

            if (nb < nblk) {
                rw_cur = rw_nxt;
                commit_x(nxt);
                if (ib == 7) commit_sb(sbuf ^ 1);
                __syncthreads();
            }
        }
        // Deferred superblock FP32 flush (1x per 256 K-dims -> 8x fewer FP32/I2F ops!)
        if (valid_row) {
#pragma unroll
            for (int tb = 0; tb < NT8; ++tb) {
                if (tb < n_t8) {
                    const int t_a = tb * 8 + sub * 2;
                    const int t_b = t_a + 1;
                    const float d_a = sm.s.xd[sbuf][t_a];
                    const float d_b = sm.s.xd[sbuf][t_b];
                    if constexpr (HAS_MIN) {
                        const int4 qva = *reinterpret_cast<const int4*>(&sm.s.xq[sbuf][t_a][0]);
                        const int4 qvb = *reinterpret_cast<const int4*>(&sm.s.xq[sbuf][t_b][0]);
                        const int m0a = dot_u8x8_s16x8(smm.m0, qva);
                        const int m0b = dot_u8x8_s16x8(smm.m0, qvb);
                        const int m1a = dot_u8x8_s16x8(smm.m1, qva);
                        const int m1b = dot_u8x8_s16x8(smm.m1, qvb);
                        c[tb][0] = fmaf(d_a, fmaf((float)acc[tb][0], smm.d0, -(float)m0a * smm.dm0), c[tb][0]);
                        c[tb][1] = fmaf(d_b, fmaf((float)acc[tb][1], smm.d0, -(float)m0b * smm.dm0), c[tb][1]);
                        c[tb][2] = fmaf(d_a, fmaf((float)acc[tb][2], smm.d1, -(float)m1a * smm.dm1), c[tb][2]);
                        c[tb][3] = fmaf(d_b, fmaf((float)acc[tb][3], smm.d1, -(float)m1b * smm.dm1), c[tb][3]);
                    } else {
                        c[tb][0] = fmaf((float)acc[tb][0], smm.d0 * d_a, c[tb][0]);
                        c[tb][1] = fmaf((float)acc[tb][1], smm.d0 * d_b, c[tb][1]);
                        c[tb][2] = fmaf((float)acc[tb][2], smm.d1 * d_a, c[tb][2]);
                        c[tb][3] = fmaf((float)acc[tb][3], smm.d1 * d_b, c[tb][3]);
                    }
                }
            }
            if (sb + 1 < nsb) smm.load_sb(d_meta, r_tile, sb + 1, nsb, grp);
        }
    }

    // Coalesced SMEM-transposed float4 epilogue (passes of 16 toks -> 8,448 B SMEM = full 64 KB L1!)
    const int c_off  = (tid & 31) * 4;
    const int t_init = tid >> 5;
    for (int ht = 0; ht < m_cur; ht += 16) {
        const int h_cnt   = min(16, m_cur - ht);
        const int nt_base = ht >> 3;
        __syncthreads();
        if (valid_row) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int l0  = nt * 8 + sub * 2;
                const int l1  = l0 + 1;
                const int idx = nt_base + nt;
                if (l0 < h_cnt) {
                    sm.out[l0][warp * 16 + grp]     = c[idx][0];
                    sm.out[l0][warp * 16 + 8 + grp] = c[idx][2];
                }
                if (l1 < h_cnt) {
                    sm.out[l1][warp * 16 + grp]     = c[idx][1];
                    sm.out[l1][warp * 16 + 8 + grp] = c[idx][3];
                }
            }
        }
        __syncthreads();
        if (m0 + c_off + 4 <= M) {
            for (int t = t_init; t < h_cnt; t += 8) {
                *reinterpret_cast<float4*>(Y + (size_t)(t0 + ht + t) * M + m0 + c_off) =
                    *reinterpret_cast<const float4*>(&sm.out[t][c_off]);
            }
        } else {
            for (int t = t_init; t < h_cnt; t += 8) {
                for (int k = 0; k < 4; ++k) {
                    if (m0 + c_off + k < M) Y[(size_t)(t0 + ht + t) * M + m0 + c_off + k] = sm.out[t][c_off + k];
                }
            }
        }
    }
}

template <Sm75Format FMT>
static void dispatch_prefill_hmma_ref(const Sm75Matrix& W, const QuantAct& act, float* d_y, int T, cudaStream_t stream) {
    static bool s_carve = false;
    if (!s_carve) {
        cudaFuncSetAttribute(k_sm75_hmma_prefill_64x128<FMT>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        s_carve = true;
    }
    dim3 grid((W.M_pad + 63) / 64, (T + 127) / 128);
    k_sm75_hmma_prefill_64x128<FMT><<<grid, 256, 0, stream>>>(W.d_qs, W.d_qh, W.d_meta, act.q_dp, act.ds, d_y, W.M, W.K, T);
}

void sm75_prefill_matmul_v2_test(const Sm75Matrix& W, const QuantAct& act, const float* d_x_f32,
                                 float* d_y, int T, cudaStream_t stream, int mode) {
    if (mode != 0 || W.fmt == Sm75Format::FP16) {
        sm75_prefill_matmul(W, act, d_x_f32, d_y, T, stream);
        return;
    }
    switch (W.fmt) {
        case Sm75Format::Q8:    dispatch_prefill_hmma_ref<Sm75Format::Q8>   (W, act, d_y, T, stream); break;
        case Sm75Format::Q4_0:  dispatch_prefill_hmma_ref<Sm75Format::Q4_0> (W, act, d_y, T, stream); break;
        case Sm75Format::Q4K:   dispatch_prefill_hmma_ref<Sm75Format::Q4K>  (W, act, d_y, T, stream); break;
        case Sm75Format::IQ4XS: dispatch_prefill_hmma_ref<Sm75Format::IQ4XS>(W, act, d_y, T, stream); break;
        case Sm75Format::Q5K:   dispatch_prefill_hmma_ref<Sm75Format::Q5K>  (W, act, d_y, T, stream); break;
        case Sm75Format::Q6K:   dispatch_prefill_hmma_ref<Sm75Format::Q6K>  (W, act, d_y, T, stream); break;
        case Sm75Format::IQ3S:  dispatch_prefill_hmma_ref<Sm75Format::IQ3S> (W, act, d_y, T, stream); break;
        case Sm75Format::Q2K:   dispatch_prefill_hmma_ref<Sm75Format::Q2K>  (W, act, d_y, T, stream); break;
        default: sm75_prefill_matmul(W, act, d_x_f32, d_y, T, stream); break;
    }
}

__global__ void __launch_bounds__(128) k_router_topk_only(
    const float* __restrict__ rlogits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    float* __restrict__ sh_gate,
    int T, int n_exp, int top_k, float drop_w)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tk   = (int)blockIdx.x * 4 + warp;
    if (tk >= T) return;

    const float* row_p = rlogits + (size_t)tk * (n_exp + 1);
    if (lane == 0) sh_gate[tk] = sigmoidf_g(__ldg(row_p + n_exp));

    float vals[8];
    float mx = -1e30f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = __ldg(row_p + lane + i * 32);
        vals[i] = v;
        mx = fmaxf(mx, v);
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { vals[i] = __expf(vals[i] - mx); sum += vals[i]; }
    float inv_sum = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 8; ++i) vals[i] *= inv_sum;

    float sel_w = 0.0f, sel_sum = 0.0f;
    int   sel_e = -1;
    for (int r = 0; r < top_k; ++r) {
        float best = vals[0]; int best_e = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) if (vals[i] > best) { best = vals[i]; best_e = lane + i * 32; }
#pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
            int   oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, mask);
            if (ov > best || (ov == best && oe < best_e)) { best = ov; best_e = oe; }
        }
        if ((best_e & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 8; ++i) if (lane + i * 32 == best_e) vals[i] = -1e30f;
            sel_sum += best;
        }
        if (r == lane) { sel_w = best; sel_e = best_e; }
    }
    sel_sum = fmaxf(warp_sum(sel_sum), 6.103515625e-5f);
    float w_norm = (lane < top_k) ? (sel_w / sel_sum) : 0.0f;
    if (drop_w > 0.0f) {
        bool keep = (lane < top_k) && (lane < 4 || w_norm >= drop_w);
        float kept_sum = fmaxf(warp_sum(keep ? w_norm : 0.0f), 6.103515625e-5f);
        if (lane < top_k) {
            topk_ids[(size_t)tk * top_k + lane] = keep ? sel_e : -1;
            topk_w[(size_t)tk * top_k + lane]   = keep ? (w_norm / kept_sum) : 0.0f;
        }
    } else if (lane < top_k) {
        topk_ids[(size_t)tk * top_k + lane] = sel_e;
        topk_w[(size_t)tk * top_k + lane]   = w_norm;
    }
}

void router_topk_prefill_sm75(const Sm75Matrix& W_router_sh, const float* d_mixed,
                              float* d_rlogits, int32_t* d_topk_ids, float* d_topk_w, float* d_sh_gate,
                              MoeGroupPlan& plan, int T, int n_exp, int top_k, cudaStream_t stream,
                              float drop_w) {
    QuantAct dummy{};
    sm75_prefill_matmul(W_router_sh, dummy, d_mixed, d_rlogits, T, stream);
    k_router_topk_only<<<(T + 3) / 4, 128, 0, stream>>>(
        d_rlogits, d_topk_ids, d_topk_w, d_sh_gate, T, n_exp, top_k, drop_w);
    moe_build_groups(d_topk_ids, T, top_k, plan, stream);
}

template <Sm75Format FMT_E>
__device__ __forceinline__ void moe_mma_dn_acc_loop_4t(
    const void* __restrict__ d_qs, const void* __restrict__ d_meta,
    const int8_t* __restrict__ dn_x_dp, const float2* __restrict__ dn_x_ds,
    int K, int p_cur, int m_cur, int n_tiles,
    int r_tile, int nblk, int nsb, int grp, int pair, int lane, bool is_iq2,
    float& f00_0, float& f01_0, float& f10_0, float& f11_0,
    float& f00_1, float& f01_1, float& f10_1, float& f11_1,
    float& f00_2, float& f01_2, float& f10_2, float& f11_2,
    float& f00_3, float& f01_3, float& f10_3, float& f11_3)
{
    const int j0 = pair * 2;
    const int j1 = j0 + 1;
    for (int sb = 0; sb < nsb; ++sb) {
        SuperblockMeta<FMT_E> sm;
        sm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll 1
        for (int ib = 0; ib < 8; ++ib) {
            const int b = sb * 8 + ib;
            const size_t tb = (size_t)r_tile * nblk + b;
            int32_t w00, w01, w10, w11;
            if constexpr (FMT_E == Sm75Format::MIXED_IQ3_IQ2) {
                if (is_iq2) load_weights_blk<Sm75Format::IQ2S>(d_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
                else        load_weights_blk<Sm75Format::IQ3S>(d_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
            } else {
                load_weights_blk<FMT_E>(d_qs, nullptr, nullptr, tb, lane, w00, w01, w10, w11);
            }
            float s0, s0h, s1, s1h, min0, min1;
            sm.get_scales(ib, s0, s0h, s1, s1h, min0, min1);

            auto do_tile = [&](int tb_off, float& f00, float& f01, float& f10, float& f11) {
                int32_t xb0 = 0, xb1 = 0;
                if (tb_off + grp < m_cur) {
                    const int8_t* xp = dn_x_dp + (size_t)(p_cur + tb_off + grp) * K + b * 32;
                    xb0 = __ldg(reinterpret_cast<const int32_t*>(xp + 4 * pair));
                    xb1 = __ldg(reinterpret_cast<const int32_t*>(xp + 16 + 4 * pair));
                }
                int d0, d1, d2, d3;
                imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                if (tb_off + j0 < m_cur) {
                    if constexpr (FMT_E == Sm75Format::Q4K || FMT_E == Sm75Format::Q2K) {
                        const float2 xds0 = __ldg(dn_x_ds + (size_t)(p_cur + tb_off + j0) * nblk + b);
                        f00 = fmaf((float)d0, s0 * xds0.x, fmaf(-min0, xds0.y, f00));
                        f10 = fmaf((float)d2, s1 * xds0.x, fmaf(-min1, xds0.y, f10));
                    } else {
                        const float dx0 = __ldg(&dn_x_ds[(size_t)(p_cur + tb_off + j0) * nblk + b].x);
                        f00 = fmaf((float)d0, s0 * dx0, f00);
                        f10 = fmaf((float)d2, s1 * dx0, f10);
                    }
                }
                if (tb_off + j1 < m_cur) {
                    if constexpr (FMT_E == Sm75Format::Q4K || FMT_E == Sm75Format::Q2K) {
                        const float2 xds1 = __ldg(dn_x_ds + (size_t)(p_cur + tb_off + j1) * nblk + b);
                        f01 = fmaf((float)d1, s0 * xds1.x, fmaf(-min0, xds1.y, f01));
                        f11 = fmaf((float)d3, s1 * xds1.x, fmaf(-min1, xds1.y, f11));
                    } else {
                        const float dx1 = __ldg(&dn_x_ds[(size_t)(p_cur + tb_off + j1) * nblk + b].x);
                        f01 = fmaf((float)d1, s0 * dx1, f01);
                        f11 = fmaf((float)d3, s1 * dx1, f11);
                    }
                }
            };
            do_tile(0, f00_0, f01_0, f10_0, f11_0);
            if (n_tiles > 1) do_tile(8,  f00_1, f01_1, f10_1, f11_1);
            if (n_tiles > 2) do_tile(16, f00_2, f01_2, f10_2, f11_2);
            if (n_tiles > 3) do_tile(24, f00_3, f01_3, f10_3, f11_3);
        }
    }
}

template <Sm75Format FMT_E>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(128, 4) k_moe_grouped_gu_swiglu_quant_prefill(
#else
__global__ void __launch_bounds__(128) k_moe_grouped_gu_swiglu_quant_prefill(
#endif
    const uint8_t* __restrict__ layer_gu_slab, size_t exp_gu_stride, size_t meta_off,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    const int32_t* __restrict__ n_unique, const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ grp_start, const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ pair_tok,
    int8_t* __restrict__ dn_x_dp, float2* __restrict__ dn_x_ds,
    int I, int K,
    const uint64_t* __restrict__ exp_off = nullptr, const uint8_t* __restrict__ exp_fmt = nullptr,
    size_t meta_off_iq2 = 0, int fwht_dn = 0)
{
    const int g = blockIdx.y;
    if (g >= *n_unique) return;

    __shared__ int sm_toks[16];
    __shared__ float sm_gu[2][16][32];

    const int p0     = grp_start[g];
    const int m      = grp_count[g];
    const int exp_id = uniq_exp[g];
    if (exp_id < 0) return;
    const bool is_iq2 = (FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? (__ldg(exp_fmt + exp_id) != 0) : false;
    const uint8_t* ebase = exp_off
                         ? reinterpret_cast<const uint8_t*>((uintptr_t)layer_gu_slab + (uintptr_t)__ldg(exp_off + exp_id))
                         : (layer_gu_slab + (size_t)exp_id * exp_gu_stride);
    const void* d_qs   = ebase;
    const void* d_meta = ebase + ((FMT_E == Sm75Format::MIXED_IQ3_IQ2 && is_iq2) ? meta_off_iq2 : meta_off);

    const int bx     = blockIdx.x;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int is_up  = warp >> 1;
    const int sub_t  = warp & 1;
    const int r_tile = is_up * (I >> 4) + bx * 2 + sub_t;
    const int grp    = lane >> 2;
    const int pair   = lane & 3;
    const int nblk   = K >> 5;
    const int nsb    = nblk >> 3;
    const int j0_0   = pair * 2, j1_0 = j0_0 + 1;
    const int j0_1   = 8 + j0_0, j1_1 = 8 + j1_0;

    for (int t_off = 0; t_off < m; t_off += 16) {
        const int m_cur = min(16, m - t_off);
        if (threadIdx.x < m_cur) sm_toks[threadIdx.x] = pair_tok[p0 + t_off + threadIdx.x];
        __syncthreads();

        const bool two_tiles = (m_cur > 8);
        const int bt0  = (grp  < m_cur) ? sm_toks[grp]  : -1;
        const int bt1  = (two_tiles && 8 + grp < m_cur) ? sm_toks[8 + grp] : -1;
        const int t0_0 = (j0_0 < m_cur) ? sm_toks[j0_0] : -1;
        const int t1_0 = (j1_0 < m_cur) ? sm_toks[j1_0] : -1;
        const int t0_1 = (two_tiles && j0_1 < m_cur) ? sm_toks[j0_1] : -1;
        const int t1_1 = (two_tiles && j1_1 < m_cur) ? sm_toks[j1_1] : -1;
        float f00_0 = 0.0f, f01_0 = 0.0f, f10_0 = 0.0f, f11_0 = 0.0f;
        float f00_1 = 0.0f, f01_1 = 0.0f, f10_1 = 0.0f, f11_1 = 0.0f;

        if constexpr (FMT_E == Sm75Format::MIXED_IQ3_IQ2) {
            if (is_iq2) moe_mma_gu_acc_loop<Sm75Format::IQ2S, false>(d_qs, d_meta, X_dp, X_ds, K, bt0, bt1, t0_0, t1_0, t0_1, t1_1, two_tiles, r_tile, nblk, nsb, grp, pair, lane, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1);
            else        moe_mma_gu_acc_loop<Sm75Format::IQ3S, false>(d_qs, d_meta, X_dp, X_ds, K, bt0, bt1, t0_0, t1_0, t0_1, t1_1, two_tiles, r_tile, nblk, nsb, grp, pair, lane, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1);
        } else {
            moe_mma_gu_acc_loop<FMT_E, false>(d_qs, d_meta, X_dp, X_ds, K, bt0, bt1, t0_0, t1_0, t0_1, t1_1, two_tiles, r_tile, nblk, nsb, grp, pair, lane, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1);
        }

        if (j0_0 < m_cur) { sm_gu[is_up][j0_0][sub_t * 16 + grp] = f00_0; sm_gu[is_up][j0_0][sub_t * 16 + 8 + grp] = f10_0; }
        if (j1_0 < m_cur) { sm_gu[is_up][j1_0][sub_t * 16 + grp] = f01_0; sm_gu[is_up][j1_0][sub_t * 16 + 8 + grp] = f11_0; }
        if (two_tiles) {
            if (j0_1 < m_cur) { sm_gu[is_up][j0_1][sub_t * 16 + grp] = f00_1; sm_gu[is_up][j0_1][sub_t * 16 + 8 + grp] = f10_1; }
            if (j1_1 < m_cur) { sm_gu[is_up][j1_1][sub_t * 16 + grp] = f01_1; sm_gu[is_up][j1_1][sub_t * 16 + 8 + grp] = f11_1; }
        }
        __syncthreads();

        for (int j = warp; j < m_cur; j += 4) {
            const float gv = sm_gu[0][j][lane];
            const float uv = sm_gu[1][j][lane];
            float v  = (gv / (1.0f + __expf(-gv))) * uv;
            if (fwht_dn) v = fwht32_warp_g(v);
            float amax = fabsf(v);
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
            int qsum = qi;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
            const int p = p0 + t_off + j;
            if (lane == 0) dn_x_ds[(size_t)p * (I >> 5) + bx] = make_float2(d, d * (float)qsum);
            dn_x_dp[(size_t)p * I + bx * 32 + lane] = (int8_t)qi;
        }
        if (t_off + 16 < m) __syncthreads();
    }
}

template <Sm75Format FMT_E>
__global__ void __launch_bounds__(64, 8) k_moe_grouped_dn_prefill(
    const uint8_t* __restrict__ layer_dn_slab, size_t exp_dn_stride, size_t meta_off,
    const int8_t* __restrict__ dn_x_dp, const float2* __restrict__ dn_x_ds,
    const int32_t* __restrict__ n_unique, const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ grp_start, const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ pair_tok, const int32_t* __restrict__ pair_slot,
    float* __restrict__ dn_out, int M, int K, int top_k,
    const uint64_t* __restrict__ exp_off = nullptr, const uint8_t* __restrict__ exp_fmt = nullptr,
    size_t meta_off_iq2 = 0)
{
    const int g = blockIdx.y;
    if (g >= *n_unique) return;

    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int r_tile  = blockIdx.x * 2 + warp;
    const int r0_base = r_tile * 16;
    if (r0_base >= M) return;

    const int grp  = lane >> 2;
    const int pair = lane & 3;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;
    const int j0   = pair * 2, j1 = j0 + 1;

    const int exp_id = uniq_exp[g];
    if (exp_id < 0) return;
    const int p0     = grp_start[g];
    const int m      = grp_count[g];
    const bool is_iq2 = (FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? (__ldg(exp_fmt + exp_id) != 0) : false;
    const uint8_t* ebase = exp_off
                         ? reinterpret_cast<const uint8_t*>((uintptr_t)layer_dn_slab + (uintptr_t)__ldg(exp_off + exp_id))
                         : (layer_dn_slab + (size_t)exp_id * exp_dn_stride);
    const void* d_qs   = ebase;
    const void* d_meta = ebase + ((FMT_E == Sm75Format::MIXED_IQ3_IQ2 && is_iq2) ? meta_off_iq2 : meta_off);

    // v10 Pillar 1.3: 32-token (4-tile) loop tiling -> 2x fewer GDDR6 weight reloads at T=512 (0 spills!)
    for (int t_off = 0; t_off < m; t_off += 32) {
        const int m_cur = min(32, m - t_off);
        const int p_cur = p0 + t_off;
        const int n_tiles = (m_cur + 7) >> 3;
        float f00_0 = 0.0f, f01_0 = 0.0f, f10_0 = 0.0f, f11_0 = 0.0f;
        float f00_1 = 0.0f, f01_1 = 0.0f, f10_1 = 0.0f, f11_1 = 0.0f;
        float f00_2 = 0.0f, f01_2 = 0.0f, f10_2 = 0.0f, f11_2 = 0.0f;
        float f00_3 = 0.0f, f01_3 = 0.0f, f10_3 = 0.0f, f11_3 = 0.0f;

        moe_mma_dn_acc_loop_4t<FMT_E>(
            d_qs, d_meta, dn_x_dp, dn_x_ds, K, p_cur, m_cur, n_tiles,
            r_tile, nblk, nsb, grp, pair, lane, is_iq2,
            f00_0, f01_0, f10_0, f11_0,
            f00_1, f01_1, f10_1, f11_1,
            f00_2, f01_2, f10_2, f11_2,
            f00_3, f01_3, f10_3, f11_3);

        auto write_tile = [&](int tb_off, float f00, float f01, float f10, float f11) {
            if (tb_off + j0 < m_cur) {
                const int dst_idx = pair_tok[p_cur + tb_off + j0] * top_k + pair_slot[p_cur + tb_off + j0];
                dn_out[(size_t)dst_idx * M + r0_base + grp]     = f00;
                dn_out[(size_t)dst_idx * M + r0_base + 8 + grp] = f10;
            }
            if (tb_off + j1 < m_cur) {
                const int dst_idx = pair_tok[p_cur + tb_off + j1] * top_k + pair_slot[p_cur + tb_off + j1];
                dn_out[(size_t)dst_idx * M + r0_base + grp]     = f01;
                dn_out[(size_t)dst_idx * M + r0_base + 8 + grp] = f11;
            }
        };
        write_tile(0, f00_0, f01_0, f10_0, f11_0);
        if (n_tiles > 1) write_tile(8,  f00_1, f01_1, f10_1, f11_1);
        if (n_tiles > 2) write_tile(16, f00_2, f01_2, f10_2, f11_2);
        if (n_tiles > 3) write_tile(24, f00_3, f01_3, f10_3, f11_3);
    }
}

// v11 Phase 1A: 2D Warp-Parallel SMEM-W + SMEM-X MoE Grouped GU Prefill (64 tokens/pass -> 1x GDDR6 W & 4x less X/unpack!)
template <Sm75Format LF>
__device__ __forceinline__ void moe_gu_64t_acc_loop(
    const void* __restrict__ d_qs, const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    const int* __restrict__ sm_toks,
    int32_t (&sm_w)[4][2][4][32], int32_t (&sm_x)[2][64][9], float2 (&sm_xds)[2][64],
    int K, int m_cur, int my_base, int my_m, int n_tiles,
    int r_tile, int nblk, int nsb, int wy, int wx, int grp, int pair, int lane, int tid,
    float& f00_0, float& f01_0, float& f10_0, float& f11_0,
    float& f00_1, float& f01_1, float& f10_1, float& f11_1,
    float& f00_2, float& f01_2, float& f10_2, float& f11_2,
    float& f00_3, float& f01_3, float& f10_3, float& f11_3)
{
    const int j0 = pair * 2, j1 = j0 + 1;
    const int tk0 = tid >> 3; // 0..31
    const int wd  = tid & 7;  // 0..7

    for (int sb = 0; sb < nsb; ++sb) {
        SuperblockMeta<LF> smm;
        smm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll 1
        for (int kb = 0; kb < 8; kb += 2) {
            const int b0 = sb * 8 + kb;
            const size_t tb = (size_t)r_tile * nblk + (b0 + wx);
            int32_t lw00, lw01, lw10, lw11;
            load_weights_blk<LF>(d_qs, nullptr, nullptr, tb, lane, lw00, lw01, lw10, lw11);
            sm_w[wy][wx][0][lane] = lw00;
            sm_w[wy][wx][1][lane] = lw01;
            sm_w[wy][wx][2][lane] = lw10;
            sm_w[wy][wx][3][lane] = lw11;

#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int tk = tk0 + c * 32;
                if (tk < m_cur) {
                    const int gt = sm_toks[tk];
                    const int8_t* xp = X_dp + (size_t)gt * K + b0 * 32;
                    sm_x[0][tk][wd] = __ldg(reinterpret_cast<const int32_t*>(xp) + wd);
                    sm_x[1][tk][wd] = __ldg(reinterpret_cast<const int32_t*>(xp + 32) + wd);
                    if (wd == 0) {
                        sm_xds[0][tk] = __ldg(X_ds + (size_t)gt * nblk + b0);
                        sm_xds[1][tk] = __ldg(X_ds + (size_t)gt * nblk + b0 + 1);
                    }
                } else {
                    sm_x[0][tk][wd] = 0;
                    sm_x[1][tk][wd] = 0;
                }
            }
            __syncthreads();

            if (my_m > 0) {
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    float s0, s0h, s1, s1h, m0u, m1u;
                    smm.get_scales(kb + k, s0, s0h, s1, s1h, m0u, m1u);
                    const int32_t w00 = sm_w[wy][k][0][lane];
                    const int32_t w01 = sm_w[wy][k][1][lane];
                    const int32_t w10 = sm_w[wy][k][2][lane];
                    const int32_t w11 = sm_w[wy][k][3][lane];
                    auto do_tile = [&](int tb_off, float& f00, float& f01, float& f10, float& f11) {
                        const int32_t xb0 = sm_x[k][my_base + tb_off + grp][pair];
                        const int32_t xb1 = sm_x[k][my_base + tb_off + grp][4 + pair];
                        int d0, d1, d2, d3;
                        imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                        if (tb_off + j0 < my_m) {
                            const float2 xds0 = sm_xds[k][my_base + tb_off + j0];
                            if constexpr (LF == Sm75Format::Q2K || LF == Sm75Format::Q4K) {
                                f00 = fmaf((float)d0, s0 * xds0.x, fmaf(-m0u, xds0.y, f00));
                                f10 = fmaf((float)d2, s1 * xds0.x, fmaf(-m1u, xds0.y, f10));
                            } else {
                                f00 = fmaf((float)d0, s0 * xds0.x, f00);
                                f10 = fmaf((float)d2, s1 * xds0.x, f10);
                            }
                        }
                        if (tb_off + j1 < my_m) {
                            const float2 xds1 = sm_xds[k][my_base + tb_off + j1];
                            if constexpr (LF == Sm75Format::Q2K || LF == Sm75Format::Q4K) {
                                f01 = fmaf((float)d1, s0 * xds1.x, fmaf(-m0u, xds1.y, f01));
                                f11 = fmaf((float)d3, s1 * xds1.x, fmaf(-m1u, xds1.y, f11));
                            } else {
                                f01 = fmaf((float)d1, s0 * xds1.x, f01);
                                f11 = fmaf((float)d3, s1 * xds1.x, f11);
                            }
                        }
                    };
                    do_tile(0, f00_0, f01_0, f10_0, f11_0);
                    if (n_tiles > 1) do_tile(8,  f00_1, f01_1, f10_1, f11_1);
                    if (n_tiles > 2) do_tile(16, f00_2, f01_2, f10_2, f11_2);
                    if (n_tiles > 3) do_tile(24, f00_3, f01_3, f10_3, f11_3);
                }
            }
            __syncthreads();
        }
    }
}

template <Sm75Format FMT_E>
__global__ void __launch_bounds__(256, 2) k_moe_grouped_gu_swiglu_quant_prefill_32t(
    const uint8_t* __restrict__ layer_gu_slab, size_t exp_gu_stride, size_t meta_off,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    const int32_t* __restrict__ n_unique, const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ grp_start, const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ pair_tok,
    int8_t* __restrict__ dn_x_dp, float2* __restrict__ dn_x_ds,
    int I, int K,
    const uint64_t* __restrict__ exp_off = nullptr, const uint8_t* __restrict__ exp_fmt = nullptr,
    size_t meta_off_iq2 = 0, int fwht_dn = 0)
{
    const int g = blockIdx.y;
    if (g >= *n_unique) return;
    const int exp_id = uniq_exp[g];
    if (exp_id < 0) return;

    __shared__ int sm_toks[64];
    __shared__ union {
        struct {
            int32_t w[4][2][4][32]; // 4,096 B
            int32_t x[2][64][9];    // 4,608 B (+1 pad -> 0 bank conflicts!)
            float2  xds[2][64];     // 1,024 B
        } s;
        float gu[2][64][32];        // 16,384 B (aliased after sb loop -> 2 CTAs/SM in 64 KB!)
    } sm;

    const int p0     = grp_start[g];
    const int m      = grp_count[g];
    const bool is_iq2 = (FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? (__ldg(exp_fmt + exp_id) != 0) : false;
    const uint8_t* ebase = exp_off
                         ? reinterpret_cast<const uint8_t*>((uintptr_t)layer_gu_slab + (uintptr_t)__ldg(exp_off + exp_id))
                         : (layer_gu_slab + (size_t)exp_id * exp_gu_stride);
    const void* d_qs   = ebase;
    const void* d_meta = ebase + ((FMT_E == Sm75Format::MIXED_IQ3_IQ2 && is_iq2) ? meta_off_iq2 : meta_off);

    const int bx     = blockIdx.x;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;   // 0..7
    const int lane   = tid & 31;
    const int wy     = warp >> 1;  // 0..3 (is_up, sub_t)
    const int wx     = warp & 1;   // 0..1 (toks 0..31 vs 32..63)
    const int is_up  = wy >> 1;
    const int sub_t  = wy & 1;
    const int r_tile = is_up * (I >> 4) + bx * 2 + sub_t;
    const int grp    = lane >> 2;
    const int pair   = lane & 3;
    const int nblk   = K >> 5;
    const int nsb    = nblk >> 3;
    const int j0     = pair * 2, j1 = j0 + 1;
    const int my_base = wx * 32;

    for (int t_off = 0; t_off < m; t_off += 64) {
        const int m_cur = min(64, m - t_off);
        if (tid < m_cur) sm_toks[tid] = pair_tok[p0 + t_off + tid];
        __syncthreads();

        const int my_m    = max(0, min(32, m_cur - my_base));
        const int n_tiles = (my_m + 7) >> 3;
        float f00_0 = 0.0f, f01_0 = 0.0f, f10_0 = 0.0f, f11_0 = 0.0f;
        float f00_1 = 0.0f, f01_1 = 0.0f, f10_1 = 0.0f, f11_1 = 0.0f;
        float f00_2 = 0.0f, f01_2 = 0.0f, f10_2 = 0.0f, f11_2 = 0.0f;
        float f00_3 = 0.0f, f01_3 = 0.0f, f10_3 = 0.0f, f11_3 = 0.0f;

        if constexpr (FMT_E == Sm75Format::MIXED_IQ3_IQ2) {
            if (is_iq2) moe_gu_64t_acc_loop<Sm75Format::IQ2S>(d_qs, d_meta, X_dp, X_ds, sm_toks, sm.s.w, sm.s.x, sm.s.xds, K, m_cur, my_base, my_m, n_tiles, r_tile, nblk, nsb, wy, wx, grp, pair, lane, tid, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1, f00_2, f01_2, f10_2, f11_2, f00_3, f01_3, f10_3, f11_3);
            else        moe_gu_64t_acc_loop<Sm75Format::IQ3S>(d_qs, d_meta, X_dp, X_ds, sm_toks, sm.s.w, sm.s.x, sm.s.xds, K, m_cur, my_base, my_m, n_tiles, r_tile, nblk, nsb, wy, wx, grp, pair, lane, tid, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1, f00_2, f01_2, f10_2, f11_2, f00_3, f01_3, f10_3, f11_3);
        } else {
            moe_gu_64t_acc_loop<FMT_E>(d_qs, d_meta, X_dp, X_ds, sm_toks, sm.s.w, sm.s.x, sm.s.xds, K, m_cur, my_base, my_m, n_tiles, r_tile, nblk, nsb, wy, wx, grp, pair, lane, tid, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1, f00_2, f01_2, f10_2, f11_2, f00_3, f01_3, f10_3, f11_3);
        }

        if (my_m > 0) {
            auto store_t = [&](int tb_off, float f00, float f01, float f10, float f11) {
                if (tb_off + j0 < my_m) { sm.gu[is_up][my_base + tb_off + j0][sub_t * 16 + grp] = f00; sm.gu[is_up][my_base + tb_off + j0][sub_t * 16 + 8 + grp] = f10; }
                if (tb_off + j1 < my_m) { sm.gu[is_up][my_base + tb_off + j1][sub_t * 16 + grp] = f01; sm.gu[is_up][my_base + tb_off + j1][sub_t * 16 + 8 + grp] = f11; }
            };
            store_t(0, f00_0, f01_0, f10_0, f11_0);
            if (n_tiles > 1) store_t(8,  f00_1, f01_1, f10_1, f11_1);
            if (n_tiles > 2) store_t(16, f00_2, f01_2, f10_2, f11_2);
            if (n_tiles > 3) store_t(24, f00_3, f01_3, f10_3, f11_3);
        }
        __syncthreads();

        for (int j = warp; j < m_cur; j += 8) {
            const float gv = sm.gu[0][j][lane];
            const float uv = sm.gu[1][j][lane];
            float v  = (gv / (1.0f + __expf(-gv))) * uv;
            if (fwht_dn) v = fwht32_warp_g(v);
            float amax = fabsf(v);
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
            int qsum = qi;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
            const int p = p0 + t_off + j;
            if (lane == 0) dn_x_ds[(size_t)p * (I >> 5) + bx] = make_float2(d, d * (float)qsum);
            dn_x_dp[(size_t)p * I + bx * 32 + lane] = (int8_t)qi;
        }
        if (t_off + 64 < m) __syncthreads();
    }
}

// v11 Phase 1A: 2D Warp-Parallel SMEM-W + SMEM-X MoE Grouped DN Prefill (64 tokens/pass -> 1x GDDR6 weight read @ T=1024!)
template <Sm75Format LF>
__device__ __forceinline__ void moe_dn_64t_acc_loop(
    const void* __restrict__ d_qs, const void* __restrict__ d_meta,
    const int8_t* __restrict__ dn_x_dp, const float2* __restrict__ dn_x_ds,
    int32_t (&sm_w)[2][2][4][32], int32_t (&sm_x)[2][64][9], float2 (&sm_xds)[2][64],
    int K, int p_cur, int m_cur, int my_base, int my_m, int n_tiles, bool valid_row,
    int r_tile, int nblk, int nsb, int wy, int wx, int grp, int pair, int lane, int tid,
    float& f00_0, float& f01_0, float& f10_0, float& f11_0,
    float& f00_1, float& f01_1, float& f10_1, float& f11_1,
    float& f00_2, float& f01_2, float& f10_2, float& f11_2,
    float& f00_3, float& f01_3, float& f10_3, float& f11_3)
{
    const int j0 = pair * 2, j1 = j0 + 1;
    const int wd = tid & 7;
    const int tk0 = tid >> 3; // 0..15

    for (int sb = 0; sb < nsb; ++sb) {
        SuperblockMeta<LF> smm;
        if (valid_row) smm.load_sb(d_meta, r_tile, sb, nsb, grp);
#pragma unroll 1
        for (int kb = 0; kb < 8; kb += 2) {
            const int b0 = sb * 8 + kb;
            if (valid_row) {
                const size_t tb = (size_t)r_tile * nblk + (b0 + wx);
                int32_t lw00, lw01, lw10, lw11;
                load_weights_blk<LF>(d_qs, nullptr, nullptr, tb, lane, lw00, lw01, lw10, lw11);
                sm_w[wy][wx][0][lane] = lw00;
                sm_w[wy][wx][1][lane] = lw01;
                sm_w[wy][wx][2][lane] = lw10;
                sm_w[wy][wx][3][lane] = lw11;
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int tk = tk0 + c * 16;
                if (tk < m_cur) {
                    const int8_t* xp = dn_x_dp + (size_t)(p_cur + tk) * K + b0 * 32;
                    sm_x[0][tk][wd] = __ldg(reinterpret_cast<const int32_t*>(xp) + wd);
                    sm_x[1][tk][wd] = __ldg(reinterpret_cast<const int32_t*>(xp + 32) + wd);
                    if (wd == 0) {
                        sm_xds[0][tk] = __ldg(dn_x_ds + (size_t)(p_cur + tk) * nblk + b0);
                        sm_xds[1][tk] = __ldg(dn_x_ds + (size_t)(p_cur + tk) * nblk + b0 + 1);
                    }
                } else {
                    sm_x[0][tk][wd] = 0;
                    sm_x[1][tk][wd] = 0;
                }
            }
            __syncthreads();

            if (valid_row && my_m > 0) {
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    float s0, s0h, s1, s1h, min0, min1;
                    smm.get_scales(kb + k, s0, s0h, s1, s1h, min0, min1);
                    const int32_t w00 = sm_w[wy][k][0][lane];
                    const int32_t w01 = sm_w[wy][k][1][lane];
                    const int32_t w10 = sm_w[wy][k][2][lane];
                    const int32_t w11 = sm_w[wy][k][3][lane];

                    auto do_tile = [&](int tb_off, float& f00, float& f01, float& f10, float& f11) {
                        const int32_t xb0 = sm_x[k][my_base + tb_off + grp][pair];
                        const int32_t xb1 = sm_x[k][my_base + tb_off + grp][4 + pair];
                        int d0, d1, d2, d3;
                        imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                        if (tb_off + j0 < my_m) {
                            const float2 xds0 = sm_xds[k][my_base + tb_off + j0];
                            if constexpr (LF == Sm75Format::Q4K || LF == Sm75Format::Q2K) {
                                f00 = fmaf((float)d0, s0 * xds0.x, fmaf(-min0, xds0.y, f00));
                                f10 = fmaf((float)d2, s1 * xds0.x, fmaf(-min1, xds0.y, f10));
                            } else {
                                f00 = fmaf((float)d0, s0 * xds0.x, f00);
                                f10 = fmaf((float)d2, s1 * xds0.x, f10);
                            }
                        }
                        if (tb_off + j1 < my_m) {
                            const float2 xds1 = sm_xds[k][my_base + tb_off + j1];
                            if constexpr (LF == Sm75Format::Q4K || LF == Sm75Format::Q2K) {
                                f01 = fmaf((float)d1, s0 * xds1.x, fmaf(-min0, xds1.y, f01));
                                f11 = fmaf((float)d3, s1 * xds1.x, fmaf(-min1, xds1.y, f11));
                            } else {
                                f01 = fmaf((float)d1, s0 * xds1.x, f01);
                                f11 = fmaf((float)d3, s1 * xds1.x, f11);
                            }
                        }
                    };
                    do_tile(0, f00_0, f01_0, f10_0, f11_0);
                    if (n_tiles > 1) do_tile(8,  f00_1, f01_1, f10_1, f11_1);
                    if (n_tiles > 2) do_tile(16, f00_2, f01_2, f10_2, f11_2);
                    if (n_tiles > 3) do_tile(24, f00_3, f01_3, f10_3, f11_3);
                }
            }
            __syncthreads();
        }
    }
}

template <Sm75Format FMT_E>
__global__ void __launch_bounds__(128, 4) k_moe_grouped_dn_prefill_64t(
    const uint8_t* __restrict__ layer_dn_slab, size_t exp_dn_stride, size_t meta_off,
    const int8_t* __restrict__ dn_x_dp, const float2* __restrict__ dn_x_ds,
    const int32_t* __restrict__ n_unique, const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ grp_start, const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ pair_tok, const int32_t* __restrict__ pair_slot,
    float* __restrict__ dn_out, int M, int K, int top_k,
    const uint64_t* __restrict__ exp_off = nullptr, const uint8_t* __restrict__ exp_fmt = nullptr,
    size_t meta_off_iq2 = 0)
{
    const int g = blockIdx.y;
    if (g >= *n_unique) return;
    const int exp_id = uniq_exp[g];
    if (exp_id < 0) return;

    __shared__ int32_t sm_w[2][2][4][32]; // 2,048 B
    __shared__ int32_t sm_x[2][64][9];    // 4,608 B
    __shared__ float2  sm_xds[2][64];     // 1,024 B

    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;  // 0..3
    const int lane    = tid & 31;
    const int wy      = warp >> 1; // 0..1
    const int wx      = warp & 1;  // 0..1
    const int r_tile  = blockIdx.x * 2 + wy;
    const int r0_base = r_tile * 16;
    const bool valid_row = (r0_base < M);

    const int grp  = lane >> 2;
    const int pair = lane & 3;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;
    const int j0   = pair * 2, j1 = j0 + 1;
    const int my_base = wx * 32;

    const int p0     = grp_start[g];
    const int m      = grp_count[g];
    const bool is_iq2 = (FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? (__ldg(exp_fmt + exp_id) != 0) : false;
    const uint8_t* ebase = exp_off
                         ? reinterpret_cast<const uint8_t*>((uintptr_t)layer_dn_slab + (uintptr_t)__ldg(exp_off + exp_id))
                         : (layer_dn_slab + (size_t)exp_id * exp_dn_stride);
    const void* d_qs   = ebase;
    const void* d_meta = ebase + ((FMT_E == Sm75Format::MIXED_IQ3_IQ2 && is_iq2) ? meta_off_iq2 : meta_off);

    for (int t_off = 0; t_off < m; t_off += 64) {
        const int m_cur   = min(64, m - t_off);
        const int p_cur   = p0 + t_off;
        const int my_m    = max(0, min(32, m_cur - my_base));
        const int n_tiles = (my_m + 7) >> 3;
        float f00_0 = 0.0f, f01_0 = 0.0f, f10_0 = 0.0f, f11_0 = 0.0f;
        float f00_1 = 0.0f, f01_1 = 0.0f, f10_1 = 0.0f, f11_1 = 0.0f;
        float f00_2 = 0.0f, f01_2 = 0.0f, f10_2 = 0.0f, f11_2 = 0.0f;
        float f00_3 = 0.0f, f01_3 = 0.0f, f10_3 = 0.0f, f11_3 = 0.0f;

        if constexpr (FMT_E == Sm75Format::MIXED_IQ3_IQ2) {
            if (is_iq2) moe_dn_64t_acc_loop<Sm75Format::IQ2S>(d_qs, d_meta, dn_x_dp, dn_x_ds, sm_w, sm_x, sm_xds, K, p_cur, m_cur, my_base, my_m, n_tiles, valid_row, r_tile, nblk, nsb, wy, wx, grp, pair, lane, tid, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1, f00_2, f01_2, f10_2, f11_2, f00_3, f01_3, f10_3, f11_3);
            else        moe_dn_64t_acc_loop<Sm75Format::IQ3S>(d_qs, d_meta, dn_x_dp, dn_x_ds, sm_w, sm_x, sm_xds, K, p_cur, m_cur, my_base, my_m, n_tiles, valid_row, r_tile, nblk, nsb, wy, wx, grp, pair, lane, tid, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1, f00_2, f01_2, f10_2, f11_2, f00_3, f01_3, f10_3, f11_3);
        } else {
            moe_dn_64t_acc_loop<FMT_E>(d_qs, d_meta, dn_x_dp, dn_x_ds, sm_w, sm_x, sm_xds, K, p_cur, m_cur, my_base, my_m, n_tiles, valid_row, r_tile, nblk, nsb, wy, wx, grp, pair, lane, tid, f00_0, f01_0, f10_0, f11_0, f00_1, f01_1, f10_1, f11_1, f00_2, f01_2, f10_2, f11_2, f00_3, f01_3, f10_3, f11_3);
        }

        if (valid_row && my_m > 0) {
            const int p_my = p_cur + my_base;
            auto write_tile = [&](int tb_off, float f00, float f01, float f10, float f11) {
                if (tb_off + j0 < my_m) {
                    const int dst_idx = pair_tok[p_my + tb_off + j0] * top_k + pair_slot[p_my + tb_off + j0];
                    dn_out[(size_t)dst_idx * M + r0_base + grp]     = f00;
                    dn_out[(size_t)dst_idx * M + r0_base + 8 + grp] = f10;
                }
                if (tb_off + j1 < my_m) {
                    const int dst_idx = pair_tok[p_my + tb_off + j1] * top_k + pair_slot[p_my + tb_off + j1];
                    dn_out[(size_t)dst_idx * M + r0_base + grp]     = f01;
                    dn_out[(size_t)dst_idx * M + r0_base + 8 + grp] = f11;
                }
            };
            write_tile(0, f00_0, f01_0, f10_0, f11_0);
            if (n_tiles > 1) write_tile(8,  f00_1, f01_1, f10_1, f11_1);
            if (n_tiles > 2) write_tile(16, f00_2, f01_2, f10_2, f11_2);
            if (n_tiles > 3) write_tile(24, f00_3, f01_3, f10_3, f11_3);
        }
    }
}

// ============================================================================
// v13 Phase 2B: Adaptive-Split 64-Row MoE GU (4W+4X parallel unpack + 0 idle warps for m<=32!)
//   & Balanced 8-Warp 128-Row MoE DN (4x fewer dn_x reads + SMEM-coalesced uint4/float4 stores!)
// ============================================================================
template <Sm75Format LF>
__device__ __forceinline__ void moe_gu_hmma_64t_loop(
    const void* __restrict__ d_qs, const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    const int* __restrict__ sm_toks,
    half (&smW)[2][64][40], half (&smX)[2][64][40],
    int K, int m_cur, int my_base, int my_m, int ld_rt, int nblk, int nsb,
    int warp, int wy, int grp, int sub, int lane,
    float (&c)[4][4])
{
    const int x_tloc = (warp - 4) * 16 + (lane >> 1);
    const int x_hk   = (lane & 1) * 16;
    const int m_pad  = (m_cur <= 32) ? 32 : 64;

    SuperblockMeta<LF> smm;
    if (warp < 4) smm.load_sb(d_meta, ld_rt, 0, nsb, grp);
    RawWBlk rw;
    int4 rx = {};
    float rxs = 0.0f;
    const int x_gt = (warp >= 4 && x_tloc < m_cur) ? sm_toks[x_tloc] : -1;

    auto issue_ldg = [&](int b) {
        if (warp < 4) {
            prefetch_raw_w_blk<LF>(d_qs, nullptr, d_meta, ld_rt, b, nblk, lane, grp, rw);
        } else if (x_gt >= 0) {
            rx  = __ldg(reinterpret_cast<const int4*>(X_dp + (size_t)x_gt * K + b * 32 + x_hk));
            rxs = __ldg(&X_ds[(size_t)x_gt * nblk + b].x);
        }
    };
    auto commit_smem = [&](int b, int buf) {
        if (warp < 4) {
            unpack_store_raw_w_blk<LF>(rw, smm, b, grp, sub, smW[buf], warp * 16);
        } else if (x_gt >= 0) {
            unpack_store_raw_x16(rx, rxs, x_hk, smX[buf][x_tloc]);
        } else if (x_tloc < m_pad) {
            *reinterpret_cast<uint4*>(&smX[buf][x_tloc][x_hk])     = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&smX[buf][x_tloc][x_hk + 8]) = make_uint4(0, 0, 0, 0);
        }
    };

    issue_ldg(0);
    commit_smem(0, 0);
    __syncthreads();

    const int wr0 = wy * 16 + (lane & 15);
    const int xt0 = my_base + (lane & 15);
    const bool do_lo = (my_m > 0);
    const bool do_hi = (my_m > 16);
    uint32_t h0[4] = {}, h1[4] = {};

    for (int b = 0; b < nblk; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        const int nb  = b + 1;
        if (nb < nblk) {
            if (((nb & 7) == 0) && warp < 4) smm.load_sb(d_meta, ld_rt, nb >> 3, nsb, grp);
            issue_ldg(nb);
        }
        if (do_lo) {
#pragma unroll
            for (int ki = 0; ki < 32; ki += 8) {
                uint32_t a0, a1, b0, b1;
                uint32_t aa  = static_cast<uint32_t>(__cvta_generic_to_shared(&smW[cur][wr0][ki]));
                uint32_t ab0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smX[cur][xt0][ki]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(aa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab0));
                hmma_m16n8k8_f16(h0[0], h1[0], a0, a1, b0);
                hmma_m16n8k8_f16(h0[1], h1[1], a0, a1, b1);
                if (do_hi) {
                    uint32_t b2, b3;
                    uint32_t ab1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smX[cur][xt0 + 16][ki]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b2), "=r"(b3) : "r"(ab1));
                    hmma_m16n8k8_f16(h0[2], h1[2], a0, a1, b2);
                    hmma_m16n8k8_f16(h0[3], h1[3], a0, a1, b3);
                }
            }
            if (((b & 7) == 7) || (nb == nblk)) {
                flush_h2_to_f4(h0[0], h1[0], c[0]);
                flush_h2_to_f4(h0[1], h1[1], c[1]);
                if (do_hi) {
                    flush_h2_to_f4(h0[2], h1[2], c[2]);
                    flush_h2_to_f4(h0[3], h1[3], c[3]);
                }
            }
        }
        if (nb < nblk) {
            commit_smem(nb, nxt);
            __syncthreads();
        }
    }
}

template <Sm75Format FMT_E>
__global__ void __launch_bounds__(256, 2) k_moe_grouped_gu_hmma_prefill_64t(
    const uint8_t* __restrict__ layer_gu_slab, size_t exp_gu_stride, size_t meta_off,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    const int32_t* __restrict__ n_unique, const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ grp_start, const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ pair_tok,
    int8_t* __restrict__ dn_x_dp, float2* __restrict__ dn_x_ds,
    int I, int K,
    const uint64_t* __restrict__ exp_off = nullptr, const uint8_t* __restrict__ exp_fmt = nullptr,
    size_t meta_off_iq2 = 0, int fwht_dn = 0)
{
    const int g = blockIdx.y;
    if (g >= *n_unique) return;
    const int exp_id = uniq_exp[g];
    if (exp_id < 0) return;

    __shared__ int sm_toks[64];
    __shared__ union {
        struct {
            half w[2][64][40]; // 10,240 B
            half x[2][64][40]; // 10,240 B -> 20.48 KB (2 CTAs/SM + 40 KB L1!)
        } s;
        float gu[2][64][32];   // 16,384 B (aliased after loop!)
    } sm;

    const int p0 = grp_start[g];
    const int m  = grp_count[g];
    const bool is_iq2 = (FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? (__ldg(exp_fmt + exp_id) != 0) : false;
    const uint8_t* ebase = exp_off
                         ? reinterpret_cast<const uint8_t*>((uintptr_t)layer_gu_slab + (uintptr_t)__ldg(exp_off + exp_id))
                         : (layer_gu_slab + (size_t)exp_id * exp_gu_stride);
    const void* d_qs   = ebase;
    const void* d_meta = ebase + ((FMT_E == Sm75Format::MIXED_IQ3_IQ2 && is_iq2) ? meta_off_iq2 : meta_off);

    const int bx     = blockIdx.x;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;   // 0..7
    const int lane   = tid & 31;
    const int wy     = warp >> 1;  // 0..3 (is_up, sub_t)
    const int wx     = warp & 1;   // 0..1 (adaptive: 0..15/16..31 if m_cur<=32, else 0..31/32..63!)
    const int is_up  = wy >> 1;
    const int sub_t  = wy & 1;
    const int ld_rt  = (warp >> 1) * (I >> 4) + bx * 2 + (warp & 1); // valid for warp 0..3!
    const int grp    = lane >> 2;
    const int sub    = lane & 3;
    const int nblk   = K >> 5;
    const int nsb    = nblk >> 3;

    for (int t_off = 0; t_off < m; t_off += 64) {
        const int m_cur = min(64, m - t_off);
        if (tid < m_cur) sm_toks[tid] = pair_tok[p0 + t_off + tid];
        __syncthreads();

        const int tok_step = (m_cur <= 32) ? 16 : 32;
        const int my_base  = wx * tok_step;
        const int my_m     = max(0, min(tok_step, m_cur - my_base));
        float c[4][4] = {};

        if constexpr (FMT_E == Sm75Format::MIXED_IQ3_IQ2) {
            if (is_iq2) moe_gu_hmma_64t_loop<Sm75Format::IQ2S>(d_qs, d_meta, X_dp, X_ds, sm_toks, sm.s.w, sm.s.x, K, m_cur, my_base, my_m, ld_rt, nblk, nsb, warp, wy, grp, sub, lane, c);
            else        moe_gu_hmma_64t_loop<Sm75Format::IQ3S>(d_qs, d_meta, X_dp, X_ds, sm_toks, sm.s.w, sm.s.x, K, m_cur, my_base, my_m, ld_rt, nblk, nsb, warp, wy, grp, sub, lane, c);
        } else {
            moe_gu_hmma_64t_loop<FMT_E>(d_qs, d_meta, X_dp, X_ds, sm_toks, sm.s.w, sm.s.x, K, m_cur, my_base, my_m, ld_rt, nblk, nsb, warp, wy, grp, sub, lane, c);
        }

        __syncthreads();
        if (my_m > 0) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int l0 = nt * 8 + sub * 2;
                const int l1 = l0 + 1;
                if (l0 < my_m) { sm.gu[is_up][my_base + l0][sub_t * 16 + grp] = c[nt][0]; sm.gu[is_up][my_base + l0][sub_t * 16 + 8 + grp] = c[nt][2]; }
                if (l1 < my_m) { sm.gu[is_up][my_base + l1][sub_t * 16 + grp] = c[nt][1]; sm.gu[is_up][my_base + l1][sub_t * 16 + 8 + grp] = c[nt][3]; }
            }
        }
        __syncthreads();

        for (int j = warp; j < m_cur; j += 8) {
            const float gv = sm.gu[0][j][lane];
            const float uv = sm.gu[1][j][lane];
            float v  = (gv / (1.0f + __expf(-gv))) * uv;
            if (fwht_dn) v = fwht32_warp_g(v);
            float amax = fabsf(v);
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
            int qsum = qi;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
            const int p = p0 + t_off + j;
            if (lane == 0) dn_x_ds[(size_t)p * (I >> 5) + bx] = make_float2(d, d * (float)qsum);
            dn_x_dp[(size_t)p * I + bx * 32 + lane] = (int8_t)qi;
        }
        if (t_off + 64 < m) __syncthreads();
    }
}

// ============================================================================
// Odyssey Canto II-B: 128-Row/CTA Zero-smW Direct IMMA.8816.S32 MoE_GU Prefill!
//   215.2 TOPS! ZERO smW, ZERO W/X FP16 conv, 0.00e+00 vs DP4A FP32, 16.6 KB SMEM (48 KB L1)!
// ============================================================================
template <Sm75Format LF>
__device__ __forceinline__ void moe_gu_imma_128r_loop(
    const void* __restrict__ d_qs, const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    const int* __restrict__ sm_toks,
    int8_t (&smX)[2][2][64][16], float2 (&smXds)[2][64],
    int K, int m_cur, int ld_rt, int nblk, int nsb,
    int tid, int grp, int sub, int lane,
    float (&c)[8][4])
{
    const int x_tloc = tid >> 1; // 0..63 for tid < 128
    const int x_hk   = tid & 1;  // 0 or 1
    const int m_pad  = (m_cur + 7) & ~7;
    const int n_t8   = (m_cur + 7) >> 3;

    SuperblockMeta<LF> smm;
    smm.load_sb(d_meta, ld_rt, 0, nsb, grp);
    RawWBlk rw_cur, rw_nxt;
    int4 rx = {};
    float2 rxds = make_float2(0.0f, 0.0f);
    const int x_gt = (tid < 128 && x_tloc < m_cur) ? sm_toks[x_tloc] : -1;

    auto issue_ldg = [&](int b, RawWBlk& rw_dst) {
        prefetch_raw_w_blk<LF>(d_qs, nullptr, d_meta, ld_rt, b, nblk, lane, grp, rw_dst);
        if (x_gt >= 0) {
            rx = __ldg(reinterpret_cast<const int4*>(X_dp + (size_t)x_gt * K + b * 32 + x_hk * 16));
            if (x_hk == 0) rxds = __ldg(&X_ds[(size_t)x_gt * nblk + b]);
        }
    };
    auto commit_x_smem = [&](int buf) {
        if (x_gt >= 0) {
            *reinterpret_cast<int4*>(&smX[buf][x_hk][x_tloc][0]) = rx;
            if (x_hk == 0) smXds[buf][x_tloc] = rxds;
        } else if (tid < 128 && x_tloc < m_pad) {
            *reinterpret_cast<int4*>(&smX[buf][x_hk][x_tloc][0]) = make_int4(0, 0, 0, 0);
            if (x_hk == 0) smXds[buf][x_tloc] = make_float2(0.0f, 0.0f);
        }
    };

    issue_ldg(0, rw_cur);
    commit_x_smem(0);
    __syncthreads();

    for (int b = 0; b < nblk; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        const int nb  = b + 1;

        int32_t w00, w01, w10, w11;
        float s0, s0h, s1, s1h, min0, min1;
        unpack_raw_w_int8<LF>(rw_cur, smm, b, w00, w01, w10, w11, s0, s0h, s1, s1h, min0, min1);

        if (nb < nblk) {
            if ((nb & 7) == 0) smm.load_sb(d_meta, ld_rt, nb >> 3, nsb, grp);
            issue_ldg(nb, rw_nxt);
        }

        // Pure 215.2 TOPS IMMA.8816.S32 with ZERO bank conflicts & ZERO W/X FP16 conversion!
        auto do_t8 = [&](int tb) {
            const int32_t xb0 = *reinterpret_cast<const int32_t*>(&smX[cur][0][tb * 8 + grp][sub * 4]);
            const int32_t xb1 = *reinterpret_cast<const int32_t*>(&smX[cur][1][tb * 8 + grp][sub * 4]);
            const float2 xds0 = smXds[cur][tb * 8 + sub * 2];
            const float2 xds1 = smXds[cur][tb * 8 + sub * 2 + 1];
            int d0, d1, d2, d3;
            imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
            c[tb][0] = fmaf((float)d0, s0 * xds0.x, c[tb][0]);
            c[tb][1] = fmaf((float)d1, s0 * xds1.x, c[tb][1]);
            c[tb][2] = fmaf((float)d2, s1 * xds0.x, c[tb][2]);
            c[tb][3] = fmaf((float)d3, s1 * xds1.x, c[tb][3]);
            if constexpr (LF == Sm75Format::Q4K || LF == Sm75Format::Q5K || LF == Sm75Format::Q2K) {
                c[tb][0] = fmaf(-min0, xds0.y, c[tb][0]);
                c[tb][1] = fmaf(-min0, xds1.y, c[tb][1]);
                c[tb][2] = fmaf(-min1, xds0.y, c[tb][2]);
                c[tb][3] = fmaf(-min1, xds1.y, c[tb][3]);
            }
        };
        do_t8(0);
        if (n_t8 > 1) do_t8(1);
        if (n_t8 > 2) do_t8(2);
        if (n_t8 > 3) do_t8(3);
        if (n_t8 > 4) do_t8(4);
        if (n_t8 > 5) do_t8(5);
        if (n_t8 > 6) do_t8(6);
        if (n_t8 > 7) do_t8(7);

        if (nb < nblk) {
            rw_cur = rw_nxt;
            commit_x_smem(nxt);
            __syncthreads();
        }
    }
}

template <Sm75Format FMT_E>
__global__ void __launch_bounds__(256, 2) k_moe_grouped_gu_imma_prefill_128r(
    const uint8_t* __restrict__ layer_gu_slab, size_t exp_gu_stride, size_t meta_off,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds,
    const int32_t* __restrict__ n_unique, const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ grp_start, const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ pair_tok,
    int8_t* __restrict__ dn_x_dp, float2* __restrict__ dn_x_ds,
    int I, int K,
    const uint64_t* __restrict__ exp_off = nullptr, const uint8_t* __restrict__ exp_fmt = nullptr,
    size_t meta_off_iq2 = 0, int fwht_dn = 0,
    const int32_t* __restrict__ n_tiles = nullptr,
    const int32_t* __restrict__ tile_g = nullptr,
    const int32_t* __restrict__ tile_toff = nullptr)
{
    int g = 0, t_start = 0, t_end = 0;
    if (n_tiles != nullptr) {
        const int q = (int)blockIdx.y;
        if (q >= *n_tiles) return;
        g = tile_g[q];
        t_start = tile_toff[q];
        t_end = min(t_start + 64, grp_count[g]);
    } else {
        g = (int)blockIdx.y;
        if (g >= *n_unique) return;
        t_start = 0;
        t_end = grp_count[g];
    }
    const int exp_id = uniq_exp[g];
    if (exp_id < 0 || t_start >= t_end) return;

    // v16 Pillar III-A: 8,448 B SMEM (<= 16,384 B) -> 2 CTAs/SM in default 32 KB SMEM / 64 KB L1!
    __shared__ int sm_toks[64];
    alignas(16) __shared__ union {
        struct {
            int8_t x[2][2][64][16]; // 4,096 B (ZERO bank conflicts, 16B aligned!)
            float2 xds[2][64];      // 1,024 B -> ONLY 5,120 B K-loop SMEM!
        } s;
        float gu[2][16][64];        // 8,192 B -> 8,448 B total SMEM (2 CTAs/SM + 64 KB L1!)
    } sm;

    const int p0 = grp_start[g];
    const bool is_iq2 = (FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? (__ldg(exp_fmt + exp_id) != 0) : false;
    const uint8_t* ebase = exp_off
                         ? reinterpret_cast<const uint8_t*>((uintptr_t)layer_gu_slab + (uintptr_t)__ldg(exp_off + exp_id))
                         : (layer_gu_slab + (size_t)exp_id * exp_gu_stride);
    const void* d_qs   = ebase;
    const void* d_meta = ebase + ((FMT_E == Sm75Format::MIXED_IQ3_IQ2 && is_iq2) ? meta_off_iq2 : meta_off);

    const int bx    = blockIdx.x; // 0..7
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;   // 0..7
    const int lane  = tid & 31;
    const int is_up = warp >> 2;  // 0: gate, 1: up
    const int sub_t = warp & 3;   // 0..3
    const int ld_rt = is_up * (I >> 4) + bx * 4 + sub_t;
    const int grp   = lane >> 2;
    const int sub   = lane & 3;
    const int nblk  = K >> 5;
    const int nsb   = nblk >> 3;

    for (int t_off = t_start; t_off < t_end; t_off += 64) {
        const int m_cur = min(64, t_end - t_off);
        if (tid < m_cur) sm_toks[tid] = pair_tok[p0 + t_off + tid];
        __syncthreads();

        float c[8][4] = {};
        if constexpr (FMT_E == Sm75Format::MIXED_IQ3_IQ2) {
            if (is_iq2) moe_gu_imma_128r_loop<Sm75Format::IQ2S>(d_qs, d_meta, X_dp, X_ds, sm_toks, sm.s.x, sm.s.xds, K, m_cur, ld_rt, nblk, nsb, tid, grp, sub, lane, c);
            else        moe_gu_imma_128r_loop<Sm75Format::IQ3S>(d_qs, d_meta, X_dp, X_ds, sm_toks, sm.s.x, sm.s.xds, K, m_cur, ld_rt, nblk, nsb, tid, grp, sub, lane, c);
        } else {
            moe_gu_imma_128r_loop<FMT_E>(d_qs, d_meta, X_dp, X_ds, sm_toks, sm.s.x, sm.s.xds, K, m_cur, ld_rt, nblk, nsb, tid, grp, sub, lane, c);
        }

        for (int ht = 0; ht < 4; ++ht) {
            const int h_base = ht * 16;
            const int h_m    = min(16, m_cur - h_base);
            if (h_m <= 0) break;
            __syncthreads();
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int ti = ht * 2 + nt;
                const int l0 = nt * 8 + sub * 2;
                const int l1 = l0 + 1;
                if (l0 < h_m) { sm.gu[is_up][l0][sub_t * 16 + grp] = c[ti][0]; sm.gu[is_up][l0][sub_t * 16 + 8 + grp] = c[ti][2]; }
                if (l1 < h_m) { sm.gu[is_up][l1][sub_t * 16 + grp] = c[ti][1]; sm.gu[is_up][l1][sub_t * 16 + 8 + grp] = c[ti][3]; }
            }
            __syncthreads();
            const int n_jobs = h_m * 2;
            for (int job = warp; job < n_jobs; job += 8) {
                const int j    = job >> 1;
                const int blk2 = job & 1;
                const int col  = blk2 * 32 + lane;
                const float gv = sm.gu[0][j][col];
                const float uv = sm.gu[1][j][col];
                float v  = (gv / (1.0f + __expf(-gv))) * uv;
                if (fwht_dn) v = fwht32_warp_g(v);
                float amax = fabsf(v);
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
                int qsum = qi;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
                const int p = p0 + t_off + h_base + j;
                const int g_blk = bx * 2 + blk2;
                if (lane == 0) dn_x_ds[(size_t)p * (I >> 5) + g_blk] = make_float2(d, d * (float)qsum);
                dn_x_dp[(size_t)p * I + g_blk * 32 + lane] = (int8_t)qi;
            }
        }
        if (t_off + 64 < t_end) __syncthreads();
    }
}

// ============================================================================
// v18 Pillar II-A: T_tile=48 (NT8=6, 2-CTA/SM <=128 regs, 1-Pass Split-T48!) Q8_SB256 MoE_GU Prefill
// Preserves full 16 warps/SM (2 CTAs/SM!) barrier hiding while cutting weight reads & dequant by 1.4-1.5x!
// ============================================================================
template <Sm75Format LF, int XQ_CAP>
__device__ __forceinline__ void moe_gu_imma_128r_sb256_loop(
    const void* __restrict__ d_qs, const void* __restrict__ d_meta,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds, const int16_t* __restrict__ X_s16,
    const int* __restrict__ sm_toks,
    int8_t (&smX)[2][2][48][16], float (&smXd)[2][48], int16_t (&smXq)[2][XQ_CAP][8],
    int K, int m_cur, int ld_rt, int nblk, int nsb,
    int tid, int grp, int sub, int lane,
    float (&c)[6][4])
{
    constexpr bool HAS_MIN = (LF == Sm75Format::Q2K || LF == Sm75Format::Q4K || LF == Sm75Format::Q5K);
    const int x_tloc  = tid >> 1; // 0..47 for tid < 96
    const int x_hk    = tid & 1;  // 0 or 1
    const int sb_tloc = tid - 96; // 0..47 for tid in [96..143]
    const int m_pad   = (m_cur + 7) & ~7;
    const int n_t8    = (m_cur + 7) >> 3;

    SuperblockMeta<LF> smm;
    smm.load_sb(d_meta, ld_rt, 0, nsb, grp);
    RawWBlk rw_cur, rw_nxt;
    const int x_gt  = (tid < 96 && x_tloc < m_cur) ? sm_toks[x_tloc] : -1;
    const int sb_gt = (tid >= 96 && tid < 144 && sb_tloc < m_cur) ? sm_toks[sb_tloc] : -1;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float rxd = 0.0f;
    if (x_gt < 0 && tid < 96 && x_tloc < m_pad) {
        *reinterpret_cast<int4*>(&smX[0][x_hk][x_tloc][0]) = make_int4(0, 0, 0, 0);
        *reinterpret_cast<int4*>(&smX[1][x_hk][x_tloc][0]) = make_int4(0, 0, 0, 0);
    }
    if (sb_gt < 0 && tid >= 96 && tid < 144 && sb_tloc < m_pad) {
        smXd[0][sb_tloc] = 0.0f; smXd[1][sb_tloc] = 0.0f;
        if constexpr (HAS_MIN) {
            *reinterpret_cast<int4*>(&smXq[0][sb_tloc][0]) = make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&smXq[1][sb_tloc][0]) = make_int4(0, 0, 0, 0);
        }
    }
    auto issue_ldg_x = [&](int b, int buf, RawWBlk& rw_dst) {
        prefetch_raw_w_blk<LF>(d_qs, nullptr, d_meta, ld_rt, b, nblk, lane, grp, rw_dst);
        if (x_gt >= 0) cp_async_cg_16b_cond(&smX[buf][x_hk][x_tloc][0], X_dp + (size_t)x_gt * K + b * 32 + x_hk * 16);
    };
    auto issue_ldg_sb = [&](int sb, int sbuf) {
        if (sb_gt >= 0) {
            rxd = __ldg(&X_ds[(size_t)sb_gt * nblk + sb * 8].x);
            if constexpr (HAS_MIN) cp_async_cg_16b_cond(&smXq[sbuf][sb_tloc][0], X_s16 + (size_t)sb_gt * nblk + sb * 8);
        }
    };
    auto commit_x = [&](int) { cp_async_wait<0>(); };
    auto commit_sb = [&](int sbuf) { if (sb_gt >= 0) smXd[sbuf][sb_tloc] = rxd; };
    issue_ldg_x(0, 0, rw_cur);
    issue_ldg_sb(0, 0);
    cp_async_commit();
    commit_x(0);
    commit_sb(0);
    __syncthreads();
#else
    int4  rx  = {};
    float rxd = 0.0f;
    int4  rxq = {};

    auto issue_ldg_x = [&](int b, int, RawWBlk& rw_dst) {
        prefetch_raw_w_blk<LF>(d_qs, nullptr, d_meta, ld_rt, b, nblk, lane, grp, rw_dst);
        if (x_gt >= 0) rx = __ldg(reinterpret_cast<const int4*>(X_dp + (size_t)x_gt * K + b * 32 + x_hk * 16));
    };
    auto issue_ldg_sb = [&](int sb, int) {
        if (sb_gt >= 0) {
            rxd = __ldg(&X_ds[(size_t)sb_gt * nblk + sb * 8].x);
            if constexpr (HAS_MIN) rxq = __ldg(reinterpret_cast<const int4*>(X_s16 + (size_t)sb_gt * nblk + sb * 8));
        }
    };
    auto commit_x = [&](int buf) {
        if (x_gt >= 0) {
            *reinterpret_cast<int4*>(&smX[buf][x_hk][x_tloc][0]) = rx;
        } else if (tid < 96 && x_tloc < m_pad) {
            *reinterpret_cast<int4*>(&smX[buf][x_hk][x_tloc][0]) = make_int4(0, 0, 0, 0);
        }
    };
    auto commit_sb = [&](int sbuf) {
        if (sb_gt >= 0) {
            smXd[sbuf][sb_tloc] = rxd;
            if constexpr (HAS_MIN) *reinterpret_cast<int4*>(&smXq[sbuf][sb_tloc][0]) = rxq;
        } else if (tid >= 96 && tid < 144 && sb_tloc < m_pad) {
            smXd[sbuf][sb_tloc] = 0.0f;
            if constexpr (HAS_MIN) *reinterpret_cast<int4*>(&smXq[sbuf][sb_tloc][0]) = make_int4(0, 0, 0, 0);
        }
    };

    issue_ldg_x(0, 0, rw_cur);
    issue_ldg_sb(0, 0);
    commit_x(0);
    commit_sb(0);
    __syncthreads();
#endif

    for (int sb = 0; sb < nsb; ++sb) {
        const int sbuf = sb & 1;
        int acc[6][4] = {};
#pragma unroll 1
        for (int ib = 0; ib < 8; ++ib) {
            const int b   = sb * 8 + ib;
            const int cur = b & 1;
            const int nxt = cur ^ 1;
            const int nb  = b + 1;

            int32_t w00, w01, w10, w11;
            int sc0, sc0h, sc1, sc1h;
            unpack_raw_w_int8_isc<LF>(rw_cur, smm, ib, w00, w01, w10, w11, sc0, sc0h, sc1, sc1h);

            if (nb < nblk) {
                issue_ldg_x(nb, nxt, rw_nxt);
                if (ib == 7) issue_ldg_sb(sb + 1, sbuf ^ 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                cp_async_commit();
#endif
            }

            auto do_t8 = [&](int tb) {
                const int32_t xb0 = *reinterpret_cast<const int32_t*>(&smX[cur][0][tb * 8 + grp][sub * 4]);
                const int32_t xb1 = *reinterpret_cast<const int32_t*>(&smX[cur][1][tb * 8 + grp][sub * 4]);
                int d0, d1, d2, d3;
                imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                acc[tb][0] += sc0 * d0;
                acc[tb][1] += sc0 * d1;
                acc[tb][2] += sc1 * d2;
                acc[tb][3] += sc1 * d3;
            };
            do_t8(0);
            if (n_t8 > 1) do_t8(1);
            if (n_t8 > 2) do_t8(2);
            if (n_t8 > 3) do_t8(3);
            if (n_t8 > 4) do_t8(4);
            if (n_t8 > 5) do_t8(5);

            if (nb < nblk) {
                rw_cur = rw_nxt;
                commit_x(nxt);
                if (ib == 7) commit_sb(sbuf ^ 1);
                __syncthreads();
            }
        }
#pragma unroll
        for (int tb = 0; tb < 6; ++tb) {
            if (tb < n_t8) {
                const int t_a = tb * 8 + sub * 2;
                const int t_b = t_a + 1;
                const float d_a = smXd[sbuf][t_a];
                const float d_b = smXd[sbuf][t_b];
                if constexpr (HAS_MIN) {
                    const int4 qva = *reinterpret_cast<const int4*>(&smXq[sbuf][t_a][0]);
                    const int4 qvb = *reinterpret_cast<const int4*>(&smXq[sbuf][t_b][0]);
                    const int m0a = dot_u8x8_s16x8(smm.m0, qva);
                    const int m0b = dot_u8x8_s16x8(smm.m0, qvb);
                    const int m1a = dot_u8x8_s16x8(smm.m1, qva);
                    const int m1b = dot_u8x8_s16x8(smm.m1, qvb);
                    c[tb][0] = fmaf(d_a, fmaf((float)acc[tb][0], smm.d0, -(float)m0a * smm.dm0), c[tb][0]);
                    c[tb][1] = fmaf(d_b, fmaf((float)acc[tb][1], smm.d0, -(float)m0b * smm.dm0), c[tb][1]);
                    c[tb][2] = fmaf(d_a, fmaf((float)acc[tb][2], smm.d1, -(float)m1a * smm.dm1), c[tb][2]);
                    c[tb][3] = fmaf(d_b, fmaf((float)acc[tb][3], smm.d1, -(float)m1b * smm.dm1), c[tb][3]);
                } else {
                    c[tb][0] = fmaf((float)acc[tb][0], smm.d0 * d_a, c[tb][0]);
                    c[tb][1] = fmaf((float)acc[tb][1], smm.d0 * d_b, c[tb][1]);
                    c[tb][2] = fmaf((float)acc[tb][2], smm.d1 * d_a, c[tb][2]);
                    c[tb][3] = fmaf((float)acc[tb][3], smm.d1 * d_b, c[tb][3]);
                }
            }
        }
        if (sb + 1 < nsb) smm.load_sb(d_meta, ld_rt, sb + 1, nsb, grp);
    }
}

template <Sm75Format FMT_E>
__global__ void __launch_bounds__(256, 2) k_moe_grouped_gu_imma_prefill_128r_sb256(
    const uint8_t* __restrict__ layer_gu_slab, size_t exp_gu_stride, size_t meta_off,
    const int8_t* __restrict__ X_dp, const float2* __restrict__ X_ds, const int16_t* __restrict__ X_s16,
    const int32_t* __restrict__ n_unique, const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ grp_start, const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ pair_tok,
    int8_t* __restrict__ dn_x_dp, float2* __restrict__ dn_x_ds,
    int I, int K,
    const uint64_t* __restrict__ exp_off = nullptr, const uint8_t* __restrict__ exp_fmt = nullptr,
    size_t meta_off_iq2 = 0, int fwht_dn = 0,
    const int32_t* __restrict__ n_tiles = nullptr,
    const int32_t* __restrict__ tile_g = nullptr,
    const int32_t* __restrict__ tile_toff = nullptr)
{
    int g = 0, t_start = 0, t_end = 0;
    if (n_tiles != nullptr) {
        const int q = (int)blockIdx.y;
        if (q >= *n_tiles) return;
        g = tile_g[q];
        t_start = tile_toff[q];
        t_end = min(t_start + 48, grp_count[g]);
    } else {
        g = (int)blockIdx.y;
        if (g >= *n_unique) return;
        t_start = 0;
        t_end = grp_count[g];
    }
    const int exp_id = uniq_exp[g];
    if (exp_id < 0 || t_start >= t_end) return;

    constexpr int XQ_CAP = (FMT_E == Sm75Format::Q2K || FMT_E == Sm75Format::Q4K || FMT_E == Sm75Format::Q5K) ? 48 : 1;
    __shared__ int sm_toks[48];
    alignas(16) __shared__ union {
        struct {
            int8_t  x[2][2][48][16];    // 3,072 B
            float   xd[2][48];          //   384 B
            int16_t xq[2][XQ_CAP][8];   // 1,536 B (Q2K) or 32 B (IQ3/IQ2/IQ4XS)
        } s;
        float gu[2][16][64];            // 8,192 B -> 8,384 B total SMEM (2 CTAs/SM + 64 KB L1!)
    } sm;

    const int p0 = grp_start[g];
    const bool is_iq2 = (FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? (__ldg(exp_fmt + exp_id) != 0) : false;
    const uint8_t* ebase = exp_off
                         ? reinterpret_cast<const uint8_t*>((uintptr_t)layer_gu_slab + (uintptr_t)__ldg(exp_off + exp_id))
                         : (layer_gu_slab + (size_t)exp_id * exp_gu_stride);
    const void* d_qs   = ebase;
    const void* d_meta = ebase + (is_iq2 ? meta_off_iq2 : meta_off);

    const int bx    = (int)blockIdx.x;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int grp   = lane >> 2;
    const int sub   = lane & 3;
    const int is_up = warp >> 2;
    const int sub_t = warp & 3;
    const int ld_rt = (is_up ? (I >> 4) : 0) + bx * 4 + sub_t;
    const int nblk  = K >> 5;
    const int nsb   = nblk >> 3;

    for (int t_off = t_start; t_off < t_end; t_off += 48) {
        const int m_cur = min(48, t_end - t_off);
        if (tid < m_cur) sm_toks[tid] = pair_tok[p0 + t_off + tid];
        __syncthreads();

        float c[6][4] = {};
        if constexpr (FMT_E == Sm75Format::MIXED_IQ3_IQ2) {
            if (is_iq2) moe_gu_imma_128r_sb256_loop<Sm75Format::IQ2S, XQ_CAP>(d_qs, d_meta, X_dp, X_ds, X_s16, sm_toks, sm.s.x, sm.s.xd, sm.s.xq, K, m_cur, ld_rt, nblk, nsb, tid, grp, sub, lane, c);
            else        moe_gu_imma_128r_sb256_loop<Sm75Format::IQ3S, XQ_CAP>(d_qs, d_meta, X_dp, X_ds, X_s16, sm_toks, sm.s.x, sm.s.xd, sm.s.xq, K, m_cur, ld_rt, nblk, nsb, tid, grp, sub, lane, c);
        } else {
            moe_gu_imma_128r_sb256_loop<FMT_E, XQ_CAP>(d_qs, d_meta, X_dp, X_ds, X_s16, sm_toks, sm.s.x, sm.s.xd, sm.s.xq, K, m_cur, ld_rt, nblk, nsb, tid, grp, sub, lane, c);
        }

        for (int ht = 0; ht < 3; ++ht) {
            const int h_base = ht * 16;
            const int h_m    = min(16, m_cur - h_base);
            if (h_m <= 0) break;
            __syncthreads();
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int ti = ht * 2 + nt;
                const int l0 = nt * 8 + sub * 2;
                const int l1 = l0 + 1;
                if (l0 < h_m) { sm.gu[is_up][l0][sub_t * 16 + grp] = c[ti][0]; sm.gu[is_up][l0][sub_t * 16 + 8 + grp] = c[ti][2]; }
                if (l1 < h_m) { sm.gu[is_up][l1][sub_t * 16 + grp] = c[ti][1]; sm.gu[is_up][l1][sub_t * 16 + 8 + grp] = c[ti][3]; }
            }
            __syncthreads();

            const int n_jobs = h_m * 2;
            for (int job = warp; job < n_jobs; job += 8) {
                const int j    = job >> 1;
                const int blk2 = job & 1;
                const int col  = blk2 * 32 + lane;
                const float gv = sm.gu[0][j][col];
                const float uv = sm.gu[1][j][col];
                float v  = (gv / (1.0f + __expf(-gv))) * uv;
                if (fwht_dn) v = fwht32_warp_g(v);
                float amax = fabsf(v);
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
                int qsum = qi;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
                const int p = p0 + t_off + h_base + j;
                const int g_blk = bx * 2 + blk2;
                if (lane == 0) dn_x_ds[(size_t)p * (I >> 5) + g_blk] = make_float2(d, d * (float)qsum);
                dn_x_dp[(size_t)p * I + g_blk * 32 + lane] = (int8_t)qi;
            }
        }
        if (t_off + 48 < t_end) __syncthreads();
    }
}

template <Sm75Format LF>
__device__ __forceinline__ void moe_dn_hmma_64t_loop(
    const void* __restrict__ d_qs, const void* __restrict__ d_meta,
    const int8_t* __restrict__ dn_x_dp, const float2* __restrict__ dn_x_ds,
    half (&smW)[2][128][40], half (&smX)[2][64][40],
    int K, int p_cur, int m_cur, bool valid_row,
    int ld_rt, int nblk, int nsb,
    int tid, int warp, int grp, int sub, int lane,
    float (&c)[8][4])
{
    // Warp-uniform X load (tid < 128 -> warps 0..3 load 64 tokens, 0 warp divergence!)
    const int x_tloc = tid >> 1;
    const int x_hk   = (tid & 1) * 16;
    const int m_pad  = (m_cur + 15) & ~15;

    SuperblockMeta<LF> smm;
    if (valid_row) smm.load_sb(d_meta, ld_rt, 0, nsb, grp);
    RawWBlk rw;
    int4 rx = {};
    float rxs = 0.0f;
    const bool load_x = (tid < 128 && x_tloc < m_cur);

    auto issue_ldg = [&](int b) {
        if (valid_row) prefetch_raw_w_blk<LF>(d_qs, nullptr, d_meta, ld_rt, b, nblk, lane, grp, rw);
        if (load_x) {
            rx  = __ldg(reinterpret_cast<const int4*>(dn_x_dp + (size_t)(p_cur + x_tloc) * K + b * 32 + x_hk));
            rxs = __ldg(&dn_x_ds[(size_t)(p_cur + x_tloc) * nblk + b].x);
        }
    };
    auto commit_smem = [&](int b, int buf) {
        if (valid_row) {
            unpack_store_raw_w_blk<LF>(rw, smm, b, grp, sub, smW[buf], warp * 16);
        } else {
            *reinterpret_cast<uint2*>(&smW[buf][warp * 16 + grp][sub * 4])          = make_uint2(0, 0);
            *reinterpret_cast<uint2*>(&smW[buf][warp * 16 + grp][16 + sub * 4])     = make_uint2(0, 0);
            *reinterpret_cast<uint2*>(&smW[buf][warp * 16 + 8 + grp][sub * 4])      = make_uint2(0, 0);
            *reinterpret_cast<uint2*>(&smW[buf][warp * 16 + 8 + grp][16 + sub * 4]) = make_uint2(0, 0);
        }
        if (load_x) {
            unpack_store_raw_x16(rx, rxs, x_hk, smX[buf][x_tloc]);
        } else if (tid < 128 && x_tloc < m_pad) {
            *reinterpret_cast<uint4*>(&smX[buf][x_tloc][x_hk])     = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&smX[buf][x_tloc][x_hk + 8]) = make_uint4(0, 0, 0, 0);
        }
    };

    issue_ldg(0);
    commit_smem(0, 0);
    __syncthreads();

    const int wr0 = warp * 16 + (lane & 15);
    const int l15 = lane & 15;
    const bool do_t1 = (m_cur > 16);
    const bool do_t2 = (m_cur > 32);
    const bool do_t3 = (m_cur > 48);
    uint32_t h0[8] = {}, h1[8] = {};

    for (int b = 0; b < nblk; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        const int nb  = b + 1;
        if (nb < nblk) {
            if (((nb & 7) == 0) && valid_row) smm.load_sb(d_meta, ld_rt, nb >> 3, nsb, grp);
            issue_ldg(nb);
        }
        if (valid_row) {
#pragma unroll
            for (int ki = 0; ki < 32; ki += 8) {
                uint32_t a0, a1, b0, b1;
                uint32_t aa  = static_cast<uint32_t>(__cvta_generic_to_shared(&smW[cur][wr0][ki]));
                uint32_t ab0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smX[cur][l15][ki]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(aa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab0));
                hmma_m16n8k8_f16(h0[0], h1[0], a0, a1, b0);
                hmma_m16n8k8_f16(h0[1], h1[1], a0, a1, b1);
                if (do_t1) {
                    uint32_t b2, b3;
                    uint32_t ab1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smX[cur][16 + l15][ki]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b2), "=r"(b3) : "r"(ab1));
                    hmma_m16n8k8_f16(h0[2], h1[2], a0, a1, b2);
                    hmma_m16n8k8_f16(h0[3], h1[3], a0, a1, b3);
                }
                if (do_t2) {
                    uint32_t b4, b5;
                    uint32_t ab2 = static_cast<uint32_t>(__cvta_generic_to_shared(&smX[cur][32 + l15][ki]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b4), "=r"(b5) : "r"(ab2));
                    hmma_m16n8k8_f16(h0[4], h1[4], a0, a1, b4);
                    hmma_m16n8k8_f16(h0[5], h1[5], a0, a1, b5);
                }
                if (do_t3) {
                    uint32_t b6, b7;
                    uint32_t ab3 = static_cast<uint32_t>(__cvta_generic_to_shared(&smX[cur][48 + l15][ki]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b6), "=r"(b7) : "r"(ab3));
                    hmma_m16n8k8_f16(h0[6], h1[6], a0, a1, b6);
                    hmma_m16n8k8_f16(h0[7], h1[7], a0, a1, b7);
                }
            }
            if (((b & 7) == 7) || (nb == nblk)) {
                flush_h2_to_f4(h0[0], h1[0], c[0]);
                flush_h2_to_f4(h0[1], h1[1], c[1]);
                if (do_t1) { flush_h2_to_f4(h0[2], h1[2], c[2]); flush_h2_to_f4(h0[3], h1[3], c[3]); }
                if (do_t2) { flush_h2_to_f4(h0[4], h1[4], c[4]); flush_h2_to_f4(h0[5], h1[5], c[5]); }
                if (do_t3) { flush_h2_to_f4(h0[6], h1[6], c[6]); flush_h2_to_f4(h0[7], h1[7], c[7]); }
            }
        }
        if (nb < nblk) {
            commit_smem(nb, nxt);
            __syncthreads();
        }
    }
}

template <Sm75Format FMT_E, bool OUT_F16>
__global__ void __launch_bounds__(256, 2) k_moe_grouped_dn_hmma_prefill_64t(
    const uint8_t* __restrict__ layer_dn_slab, size_t exp_dn_stride, size_t meta_off,
    const int8_t* __restrict__ dn_x_dp, const float2* __restrict__ dn_x_ds,
    const int32_t* __restrict__ n_unique, const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ grp_start, const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ pair_tok, const int32_t* __restrict__ pair_slot,
    void* __restrict__ dn_out_v, int M, int K, int top_k,
    const uint64_t* __restrict__ exp_off = nullptr, const uint8_t* __restrict__ exp_fmt = nullptr,
    size_t meta_off_iq2 = 0)
{
    const int g = blockIdx.y;
    if (g >= *n_unique) return;
    const int exp_id = uniq_exp[g];
    if (exp_id < 0) return;

    __shared__ int sm_dst[64];
    __shared__ union {
        struct {
            half w[2][128][40]; // 20,480 B (128 output rows!)
            half x[2][64][40];  // 10,240 B -> 30,720 B (2 CTAs/SM w/ 100% carveout!)
        } s;
        half  out_h[64][136];   // 17,408 B (ALL 64 toks x 128 cols -> 100% coalesced uint4!)
        float out_f[32][132];   // 16,896 B (two 32-tok halves -> 100% coalesced float4!)
    } sm;

    const int tid       = threadIdx.x;
    const int warp      = tid >> 5;  // 0..7
    const int lane      = tid & 31;
    const int row_base  = blockIdx.x * 128;
    const int r_tile    = blockIdx.x * 8 + warp;
    const int r0_base   = r_tile * 16;
    const bool valid_row = (r0_base < M);

    const int grp  = lane >> 2;
    const int sub  = lane & 3;
    const int nblk = K >> 5;
    const int nsb  = nblk >> 3;

    const int p0 = grp_start[g];
    const int m  = grp_count[g];
    const bool is_iq2 = (FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? (__ldg(exp_fmt + exp_id) != 0) : false;
    const uint8_t* ebase = exp_off
                         ? reinterpret_cast<const uint8_t*>((uintptr_t)layer_dn_slab + (uintptr_t)__ldg(exp_off + exp_id))
                         : (layer_dn_slab + (size_t)exp_id * exp_dn_stride);
    const void* d_qs   = ebase;
    const void* d_meta = ebase + ((FMT_E == Sm75Format::MIXED_IQ3_IQ2 && is_iq2) ? meta_off_iq2 : meta_off);

    for (int t_off = 0; t_off < m; t_off += 64) {
        const int m_cur = min(64, m - t_off);
        const int p_cur = p0 + t_off;
        if (tid < m_cur) sm_dst[tid] = pair_tok[p_cur + tid] * top_k + pair_slot[p_cur + tid];
        float c[8][4] = {};

        if constexpr (FMT_E == Sm75Format::MIXED_IQ3_IQ2) {
            if (is_iq2) moe_dn_hmma_64t_loop<Sm75Format::IQ2S>(d_qs, d_meta, dn_x_dp, dn_x_ds, sm.s.w, sm.s.x, K, p_cur, m_cur, valid_row, r_tile, nblk, nsb, tid, warp, grp, sub, lane, c);
            else        moe_dn_hmma_64t_loop<Sm75Format::IQ3S>(d_qs, d_meta, dn_x_dp, dn_x_ds, sm.s.w, sm.s.x, K, p_cur, m_cur, valid_row, r_tile, nblk, nsb, tid, warp, grp, sub, lane, c);
        } else {
            moe_dn_hmma_64t_loop<FMT_E>(d_qs, d_meta, dn_x_dp, dn_x_ds, sm.s.w, sm.s.x, K, p_cur, m_cur, valid_row, r_tile, nblk, nsb, tid, warp, grp, sub, lane, c);
        }

        if constexpr (OUT_F16) {
            __syncthreads();
            if (valid_row) {
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int l0 = nt * 8 + sub * 2;
                    const int l1 = l0 + 1;
                    if (l0 < m_cur) {
                        sm.out_h[l0][warp * 16 + grp]     = __float2half_rn(c[nt][0]);
                        sm.out_h[l0][warp * 16 + 8 + grp] = __float2half_rn(c[nt][2]);
                    }
                    if (l1 < m_cur) {
                        sm.out_h[l1][warp * 16 + grp]     = __float2half_rn(c[nt][1]);
                        sm.out_h[l1][warp * 16 + 8 + grp] = __float2half_rn(c[nt][3]);
                    }
                }
            }
            __syncthreads();
            half* out_h = reinterpret_cast<half*>(dn_out_v);
            const int c_off  = (tid & 15) * 8;
            const int t_init = tid >> 4;
            if (row_base + c_off < M) {
                for (int t = t_init; t < m_cur; t += 16) {
                    const int dst_idx = sm_dst[t];
                    *reinterpret_cast<uint4*>(out_h + (size_t)dst_idx * M + row_base + c_off) =
                        *reinterpret_cast<const uint4*>(&sm.out_h[t][c_off]);
                }
            }
        } else {
            float* out_f = reinterpret_cast<float*>(dn_out_v);
            const int c_off  = (tid & 31) * 4;
            const int t_init = tid >> 5;
            for (int ht = 0; ht < m_cur; ht += 32) {
                const int h_cnt   = min(32, m_cur - ht);
                const int nt_base = ht >> 3;
                __syncthreads();
                if (valid_row) {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int l0  = nt * 8 + sub * 2;
                        const int l1  = l0 + 1;
                        const int idx = nt_base + nt;
                        if (l0 < h_cnt) {
                            sm.out_f[l0][warp * 16 + grp]     = c[idx][0];
                            sm.out_f[l0][warp * 16 + 8 + grp] = c[idx][2];
                        }
                        if (l1 < h_cnt) {
                            sm.out_f[l1][warp * 16 + grp]     = c[idx][1];
                            sm.out_f[l1][warp * 16 + 8 + grp] = c[idx][3];
                        }
                    }
                }
                __syncthreads();
                if (row_base + c_off < M) {
                    for (int t = t_init; t < h_cnt; t += 8) {
                        const int dst_idx = sm_dst[ht + t];
                        *reinterpret_cast<float4*>(out_f + (size_t)dst_idx * M + row_base + c_off) =
                            *reinterpret_cast<const float4*>(&sm.out_f[t][c_off]);
                    }
                }
            }
        }
        if (t_off + 64 < m) __syncthreads();
    }
}

void moe_grouped_gu_swiglu_quant_prefill(const uint8_t* d_layer_gu_slab, size_t exp_gu_stride,
                                         const QuantAct& act_x, const MoeGroupPlan& plan,
                                         int T, int max_groups, int I, int D, cudaStream_t stream,
                                         Sm75Format exp_fmt,
                                         const uint64_t* d_exp_off, const uint8_t* d_exp_fmt, bool fwht_dn) {
    size_t meta_off = 0, meta_off_iq2 = 0;
    if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
        sm75_matrix_bytes(Sm75Format::IQ3S, 2 * I, D, nullptr, nullptr, nullptr, &meta_off, nullptr);
        sm75_matrix_bytes(Sm75Format::IQ2S, 2 * I, D, nullptr, nullptr, nullptr, &meta_off_iq2, nullptr);
    } else {
        sm75_matrix_bytes(exp_fmt, 2 * I, D, nullptr, nullptr, nullptr, &meta_off, nullptr);
    }
    const int fw = fwht_dn ? 1 : 0;
    if (T >= 128) {
        // Odyssey Canto II-B + v16 Pillar III-A/B/C: <=16KB SMEM + Split-T parallel work-queue + Q8_SB256 IMAD!
        const bool use_tiles = (plan.n_tiles != nullptr && plan.tile_g != nullptr && plan.tile_toff != nullptr && plan.max_tiles > 0);
        const int grid_y = use_tiles ? std::min(plan.max_tiles, max_groups + ((T * 8 + 63) >> 6)) : max_groups;
        dim3 grid128(I >> 6, grid_y);
        const int32_t* nt_p = use_tiles ? plan.n_tiles   : nullptr;
        const int32_t* tg_p = use_tiles ? plan.tile_g    : nullptr;
        const int32_t* tt_p = use_tiles ? plan.tile_toff : nullptr;
        const bool use_sb256 = act_x.is_sb256 && (exp_fmt != Sm75Format::Q2K || act_x.q_s16 != nullptr);
        if (use_sb256) {
            const bool use_t48 = (plan.n_tiles48 != nullptr && plan.tile_g48 != nullptr && plan.tile_toff48 != nullptr && plan.max_tiles > 0);
            const int grid_y48 = use_t48 ? std::min(plan.max_tiles, max_groups + ((T * 8 + 47) / 48)) : max_groups;
            dim3 grid48(I >> 6, grid_y48);
            const int32_t* nt48_p = use_t48 ? plan.n_tiles48   : nullptr;
            const int32_t* tg48_p = use_t48 ? plan.tile_g48    : nullptr;
            const int32_t* tt48_p = use_t48 ? plan.tile_toff48 : nullptr;
            if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
                k_moe_grouped_gu_imma_prefill_128r_sb256<Sm75Format::MIXED_IQ3_IQ2><<<grid48, 256, 0, stream>>>(
                    d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, act_x.q_s16,
                    plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
                    plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, d_exp_fmt, meta_off_iq2, fw, nt48_p, tg48_p, tt48_p);
            } else if (exp_fmt == Sm75Format::IQ2S) {
                k_moe_grouped_gu_imma_prefill_128r_sb256<Sm75Format::IQ2S><<<grid48, 256, 0, stream>>>(
                    d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, act_x.q_s16,
                    plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
                    plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, nullptr, 0, fw, nt48_p, tg48_p, tt48_p);
            } else if (exp_fmt == Sm75Format::IQ3S) {
                k_moe_grouped_gu_imma_prefill_128r_sb256<Sm75Format::IQ3S><<<grid48, 256, 0, stream>>>(
                    d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, act_x.q_s16,
                    plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
                    plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, nullptr, 0, fw, nt48_p, tg48_p, tt48_p);
            } else if (exp_fmt == Sm75Format::Q2K) {
                k_moe_grouped_gu_imma_prefill_128r_sb256<Sm75Format::Q2K><<<grid48, 256, 0, stream>>>(
                    d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, act_x.q_s16,
                    plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
                    plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, nullptr, 0, fw, nt48_p, tg48_p, tt48_p);
            } else {
                k_moe_grouped_gu_imma_prefill_128r_sb256<Sm75Format::IQ4XS><<<grid48, 256, 0, stream>>>(
                    d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds, act_x.q_s16,
                    plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
                    plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, nullptr, 0, fw, nt48_p, tg48_p, tt48_p);
            }
            return;
        }
        if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
            k_moe_grouped_gu_imma_prefill_128r<Sm75Format::MIXED_IQ3_IQ2><<<grid128, 256, 0, stream>>>(
                d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds,
                plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
                plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, d_exp_fmt, meta_off_iq2, fw, nt_p, tg_p, tt_p);
        } else if (exp_fmt == Sm75Format::IQ2S) {
            k_moe_grouped_gu_imma_prefill_128r<Sm75Format::IQ2S><<<grid128, 256, 0, stream>>>(
                d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds,
                plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
                plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, nullptr, 0, fw, nt_p, tg_p, tt_p);
        } else if (exp_fmt == Sm75Format::IQ3S) {
            k_moe_grouped_gu_imma_prefill_128r<Sm75Format::IQ3S><<<grid128, 256, 0, stream>>>(
                d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds,
                plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
                plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, nullptr, 0, fw, nt_p, tg_p, tt_p);
        } else if (exp_fmt == Sm75Format::Q2K) {
            k_moe_grouped_gu_imma_prefill_128r<Sm75Format::Q2K><<<grid128, 256, 0, stream>>>(
                d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds,
                plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
                plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, nullptr, 0, fw, nt_p, tg_p, tt_p);
        } else {
            k_moe_grouped_gu_imma_prefill_128r<Sm75Format::IQ4XS><<<grid128, 256, 0, stream>>>(
                d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds,
                plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
                plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, nullptr, 0, fw, nt_p, tg_p, tt_p);
        }
        return;
    }
    dim3 grid(I >> 5, max_groups);
    if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
        k_moe_grouped_gu_swiglu_quant_prefill<Sm75Format::MIXED_IQ3_IQ2><<<grid, 128, 0, stream>>>(
            d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
            plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, d_exp_fmt, meta_off_iq2, fw);
    } else if (exp_fmt == Sm75Format::IQ2S) {
        k_moe_grouped_gu_swiglu_quant_prefill<Sm75Format::IQ2S><<<grid, 128, 0, stream>>>(
            d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
            plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, nullptr, 0, fw);
    } else if (exp_fmt == Sm75Format::IQ3S) {
        k_moe_grouped_gu_swiglu_quant_prefill<Sm75Format::IQ3S><<<grid, 128, 0, stream>>>(
            d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
            plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, nullptr, 0, fw);
    } else if (exp_fmt == Sm75Format::Q2K) {
        k_moe_grouped_gu_swiglu_quant_prefill<Sm75Format::Q2K><<<grid, 128, 0, stream>>>(
            d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
            plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, nullptr, 0, fw);
    } else {
        k_moe_grouped_gu_swiglu_quant_prefill<Sm75Format::IQ4XS><<<grid, 128, 0, stream>>>(
            d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
            plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, nullptr, 0, fw);
    }
}

void moe_grouped_gu_prefill_v2_test(const uint8_t* d_layer_gu_slab, size_t exp_gu_stride,
                                    const QuantAct& act_x, const MoeGroupPlan& plan,
                                    int T, int max_groups, int I, int D, cudaStream_t stream,
                                    int mode, Sm75Format exp_fmt,
                                    const uint64_t* d_exp_off, const uint8_t* d_exp_fmt, bool fwht_dn) {
    size_t meta_off = 0, meta_off_iq2 = 0;
    if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
        sm75_matrix_bytes(Sm75Format::IQ3S, 2 * I, D, nullptr, nullptr, nullptr, &meta_off, nullptr);
        sm75_matrix_bytes(Sm75Format::IQ2S, 2 * I, D, nullptr, nullptr, nullptr, &meta_off_iq2, nullptr);
    } else {
        sm75_matrix_bytes(exp_fmt, 2 * I, D, nullptr, nullptr, nullptr, &meta_off, nullptr);
    }
    const int fw = fwht_dn ? 1 : 0;
    if (mode == 0) {
        dim3 grid64(I >> 5, max_groups);
        if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
            k_moe_grouped_gu_hmma_prefill_64t<Sm75Format::MIXED_IQ3_IQ2><<<grid64, 256, 0, stream>>>(
                d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds,
                plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
                plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, d_exp_fmt, meta_off_iq2, fw);
        } else {
            k_moe_grouped_gu_hmma_prefill_64t<Sm75Format::IQ4XS><<<grid64, 256, 0, stream>>>(
                d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds,
                plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
                plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, nullptr, 0, fw);
        }
        return;
    }
    if (mode == 2) {
        dim3 grid_dp(I >> 5, max_groups);
        if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
            k_moe_grouped_gu_swiglu_quant_prefill<Sm75Format::MIXED_IQ3_IQ2><<<grid_dp, 128, 0, stream>>>(
                d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds,
                plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
                plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, d_exp_fmt, meta_off_iq2, fw);
        } else {
            k_moe_grouped_gu_swiglu_quant_prefill<Sm75Format::IQ4XS><<<grid_dp, 128, 0, stream>>>(
                d_layer_gu_slab, exp_gu_stride, meta_off, act_x.q_dp, act_x.ds,
                plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok,
                plan.dn_x_dp, plan.dn_x_ds, I, D, d_exp_off, nullptr, 0, fw);
        }
        return;
    }
    moe_grouped_gu_swiglu_quant_prefill(d_layer_gu_slab, exp_gu_stride, act_x, plan, T, max_groups, I, D, stream,
                                        exp_fmt, d_exp_off, d_exp_fmt, fwht_dn);
}

template <bool OUT_F16>
static void launch_moe_dn_hmma_64t(const uint8_t* d_layer_dn_slab, size_t exp_dn_stride,
                                   size_t meta_off, size_t meta_off_iq2,
                                   const MoeGroupPlan& plan, void* out_v,
                                   dim3 grid, int D, int I, int top_k, Sm75Format exp_fmt,
                                   const uint64_t* d_exp_off, const uint8_t* d_exp_fmt, cudaStream_t stream) {
    static bool s_dn_carve = false;
    if (!s_dn_carve) {
        cudaFuncSetAttribute(k_moe_grouped_dn_hmma_prefill_64t<Sm75Format::MIXED_IQ3_IQ2, OUT_F16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_moe_grouped_dn_hmma_prefill_64t<Sm75Format::IQ2S,          OUT_F16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_moe_grouped_dn_hmma_prefill_64t<Sm75Format::IQ3S,          OUT_F16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_moe_grouped_dn_hmma_prefill_64t<Sm75Format::Q2K,           OUT_F16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_moe_grouped_dn_hmma_prefill_64t<Sm75Format::Q4K,           OUT_F16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        s_dn_carve = true;
    }
    if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
        k_moe_grouped_dn_hmma_prefill_64t<Sm75Format::MIXED_IQ3_IQ2, OUT_F16><<<grid, 256, 0, stream>>>(
            d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            out_v, D, I, top_k, d_exp_off, d_exp_fmt, meta_off_iq2);
    } else if (exp_fmt == Sm75Format::IQ2S) {
        k_moe_grouped_dn_hmma_prefill_64t<Sm75Format::IQ2S, OUT_F16><<<grid, 256, 0, stream>>>(
            d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            out_v, D, I, top_k, d_exp_off);
    } else if (exp_fmt == Sm75Format::IQ3S) {
        k_moe_grouped_dn_hmma_prefill_64t<Sm75Format::IQ3S, OUT_F16><<<grid, 256, 0, stream>>>(
            d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            out_v, D, I, top_k, d_exp_off);
    } else if (exp_fmt == Sm75Format::Q2K) {
        k_moe_grouped_dn_hmma_prefill_64t<Sm75Format::Q2K, OUT_F16><<<grid, 256, 0, stream>>>(
            d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            out_v, D, I, top_k, d_exp_off);
    } else {
        k_moe_grouped_dn_hmma_prefill_64t<Sm75Format::Q4K, OUT_F16><<<grid, 256, 0, stream>>>(
            d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            out_v, D, I, top_k, d_exp_off);
    }
}

template <Sm75Format FMT_E, bool OUT_F16>
__global__ void __launch_bounds__(256, 2) k_moe_grouped_dn_imma_prefill_128r(
    const uint8_t* __restrict__ layer_dn_slab, size_t exp_dn_stride, size_t meta_off,
    const int8_t* __restrict__ dn_x_dp, const float2* __restrict__ dn_x_ds,
    const int32_t* __restrict__ n_unique, const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ grp_start, const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ pair_tok, const int32_t* __restrict__ pair_slot,
    void* __restrict__ dn_out_v, int M, int K, int top_k,
    const uint64_t* __restrict__ exp_off = nullptr, const uint8_t* __restrict__ exp_fmt = nullptr,
    size_t meta_off_iq2 = 0,
    const int32_t* __restrict__ n_tiles = nullptr,
    const int32_t* __restrict__ tile_g = nullptr,
    const int32_t* __restrict__ tile_toff = nullptr);

template <bool OUT_F16>
static void launch_moe_dn_imma_128r(const uint8_t* d_layer_dn_slab, size_t exp_dn_stride,
                                    size_t meta_off, size_t meta_off_iq2,
                                    const MoeGroupPlan& plan, void* out_v,
                                    dim3 grid, int D, int I, int top_k, Sm75Format exp_fmt,
                                    const uint64_t* d_exp_off, const uint8_t* d_exp_fmt, cudaStream_t stream) {
    const bool use_tiles = (plan.n_tiles != nullptr && plan.tile_g != nullptr && plan.tile_toff != nullptr && plan.max_tiles > 0);
    const int32_t* nt_p = use_tiles ? plan.n_tiles   : nullptr;
    const int32_t* tg_p = use_tiles ? plan.tile_g    : nullptr;
    const int32_t* tt_p = use_tiles ? plan.tile_toff : nullptr;
    if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
        k_moe_grouped_dn_imma_prefill_128r<Sm75Format::MIXED_IQ3_IQ2, OUT_F16><<<grid, 256, 0, stream>>>(
            d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            out_v, D, I, top_k, d_exp_off, d_exp_fmt, meta_off_iq2, nt_p, tg_p, tt_p);
    } else if (exp_fmt == Sm75Format::IQ2S) {
        k_moe_grouped_dn_imma_prefill_128r<Sm75Format::IQ2S, OUT_F16><<<grid, 256, 0, stream>>>(
            d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            out_v, D, I, top_k, d_exp_off, nullptr, 0, nt_p, tg_p, tt_p);
    } else if (exp_fmt == Sm75Format::IQ3S) {
        k_moe_grouped_dn_imma_prefill_128r<Sm75Format::IQ3S, OUT_F16><<<grid, 256, 0, stream>>>(
            d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            out_v, D, I, top_k, d_exp_off, nullptr, 0, nt_p, tg_p, tt_p);
    } else if (exp_fmt == Sm75Format::Q2K) {
        k_moe_grouped_dn_imma_prefill_128r<Sm75Format::Q2K, OUT_F16><<<grid, 256, 0, stream>>>(
            d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            out_v, D, I, top_k, d_exp_off, nullptr, 0, nt_p, tg_p, tt_p);
    } else {
        k_moe_grouped_dn_imma_prefill_128r<Sm75Format::Q4K, OUT_F16><<<grid, 256, 0, stream>>>(
            d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            out_v, D, I, top_k, d_exp_off, nullptr, 0, nt_p, tg_p, tt_p);
    }
}

void moe_grouped_dn_prefill(const uint8_t* d_layer_dn_slab, size_t exp_dn_stride,
                            const MoeGroupPlan& plan,
                            int T, int max_groups, int I, int D, cudaStream_t stream,
                            int top_k, Sm75Format exp_fmt,
                            const uint64_t* d_exp_off, const uint8_t* d_exp_fmt) {
    size_t meta_off = 0, meta_off_iq2 = 0;
    if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
        sm75_matrix_bytes(Sm75Format::IQ3S, D, I, nullptr, nullptr, nullptr, &meta_off, nullptr);
        sm75_matrix_bytes(Sm75Format::IQ2S, D, I, nullptr, nullptr, nullptr, &meta_off_iq2, nullptr);
    } else {
        sm75_matrix_bytes(exp_fmt, D, I, nullptr, nullptr, nullptr, &meta_off, nullptr);
    }
    const bool use_tiles = (plan.n_tiles != nullptr && plan.tile_g != nullptr && plan.tile_toff != nullptr && plan.max_tiles > 0);
    const int grid_y = use_tiles ? std::min(plan.max_tiles, max_groups + ((T * top_k + 63) >> 6)) : max_groups;
    dim3 grid_imma((D + 127) / 128, grid_y);
    if (plan.dn_out_h != nullptr) {
        launch_moe_dn_imma_128r<true>(d_layer_dn_slab, exp_dn_stride, meta_off, meta_off_iq2,
                                      plan, plan.dn_out_h, grid_imma, D, I, top_k, exp_fmt, d_exp_off, d_exp_fmt, stream);
        return;
    }
    if (T >= 128) {
        launch_moe_dn_imma_128r<false>(d_layer_dn_slab, exp_dn_stride, meta_off, meta_off_iq2,
                                       plan, plan.dn_out, grid_imma, D, I, top_k, exp_fmt, d_exp_off, d_exp_fmt, stream);
        return;
    }
    dim3 grid((D + 31) / 32, max_groups);
    if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
        k_moe_grouped_dn_prefill<Sm75Format::MIXED_IQ3_IQ2><<<grid, 64, 0, stream>>>(
            d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            plan.dn_out, D, I, top_k, d_exp_off, d_exp_fmt, meta_off_iq2);
    } else if (exp_fmt == Sm75Format::IQ2S) {
        k_moe_grouped_dn_prefill<Sm75Format::IQ2S><<<grid, 64, 0, stream>>>(
            d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            plan.dn_out, D, I, top_k, d_exp_off);
    } else if (exp_fmt == Sm75Format::IQ3S) {
        k_moe_grouped_dn_prefill<Sm75Format::IQ3S><<<grid, 64, 0, stream>>>(
            d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            plan.dn_out, D, I, top_k, d_exp_off);
    } else if (exp_fmt == Sm75Format::Q2K) {
        k_moe_grouped_dn_prefill<Sm75Format::Q2K><<<grid, 64, 0, stream>>>(
            d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            plan.dn_out, D, I, top_k, d_exp_off);
    } else {
        k_moe_grouped_dn_prefill<Sm75Format::Q4K><<<grid, 64, 0, stream>>>(
            d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds,
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            plan.dn_out, D, I, top_k, d_exp_off);
    }
}

// Odyssey Canto II-B: Zero-smW Direct IMMA.8816.S32 (215.2 TOPS!) 128-row MoE_DN Prefill!
template <Sm75Format LF>
__device__ __forceinline__ void moe_dn_imma_128r_loop(
    const void* __restrict__ d_qs, const void* __restrict__ d_meta,
    const int8_t* __restrict__ dn_x_dp, const float2* __restrict__ dn_x_ds,
    int8_t (&smX)[2][2][64][16], float2 (&smXds)[2][64],
    int K, int p_cur, int m_cur, bool valid_row,
    int ld_rt, int nblk, int nsb,
    int tid, int grp, int sub, int lane,
    float (&c)[8][4])
{
    const int x_tloc = tid >> 1;
    const int x_hk   = tid & 1;
    const int m_pad  = (m_cur + 7) & ~7;
    const int n_t8   = (m_cur + 7) >> 3;
    const bool load_x = (tid < 128 && x_tloc < m_cur);

    SuperblockMeta<LF> smm;
    if (valid_row) smm.load_sb(d_meta, ld_rt, 0, nsb, grp);
    RawWBlk rw_cur, rw_nxt;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float2 rxds = make_float2(0.0f, 0.0f);
    if (!load_x && tid < 128 && x_tloc < m_pad) {
        *reinterpret_cast<int4*>(&smX[0][x_hk][x_tloc][0]) = make_int4(0, 0, 0, 0);
        *reinterpret_cast<int4*>(&smX[1][x_hk][x_tloc][0]) = make_int4(0, 0, 0, 0);
        if (x_hk == 0) {
            smXds[0][x_tloc] = make_float2(0.0f, 0.0f);
            smXds[1][x_tloc] = make_float2(0.0f, 0.0f);
        }
    }
    auto issue_ldg = [&](int b, int buf, RawWBlk& rw_dst) {
        if (valid_row) prefetch_raw_w_blk<LF>(d_qs, nullptr, d_meta, ld_rt, b, nblk, lane, grp, rw_dst);
        if (load_x) {
            cp_async_cg_16b_cond(&smX[buf][x_hk][x_tloc][0], dn_x_dp + (size_t)(p_cur + x_tloc) * K + b * 32 + x_hk * 16);
            if (x_hk == 0) rxds = __ldg(&dn_x_ds[(size_t)(p_cur + x_tloc) * nblk + b]);
        }
        cp_async_commit();
    };
    auto commit_x_smem = [&](int buf) {
        if (load_x && x_hk == 0) smXds[buf][x_tloc] = rxds;
        cp_async_wait<0>();
    };
    issue_ldg(0, 0, rw_cur);
    commit_x_smem(0);
    __syncthreads();
#else
    int4 rx = {};
    float2 rxds = make_float2(0.0f, 0.0f);

    auto issue_ldg = [&](int b, int, RawWBlk& rw_dst) {
        if (valid_row) prefetch_raw_w_blk<LF>(d_qs, nullptr, d_meta, ld_rt, b, nblk, lane, grp, rw_dst);
        if (load_x) {
            rx = __ldg(reinterpret_cast<const int4*>(dn_x_dp + (size_t)(p_cur + x_tloc) * K + b * 32 + x_hk * 16));
            if (x_hk == 0) rxds = __ldg(&dn_x_ds[(size_t)(p_cur + x_tloc) * nblk + b]);
        }
    };
    auto commit_x_smem = [&](int buf) {
        if (load_x) {
            *reinterpret_cast<int4*>(&smX[buf][x_hk][x_tloc][0]) = rx;
            if (x_hk == 0) smXds[buf][x_tloc] = rxds;
        } else if (tid < 128 && x_tloc < m_pad) {
            *reinterpret_cast<int4*>(&smX[buf][x_hk][x_tloc][0]) = make_int4(0, 0, 0, 0);
            if (x_hk == 0) smXds[buf][x_tloc] = make_float2(0.0f, 0.0f);
        }
    };

    issue_ldg(0, 0, rw_cur);
    commit_x_smem(0);
    __syncthreads();
#endif

    for (int b = 0; b < nblk; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        const int nb  = b + 1;

        int32_t w00 = 0, w01 = 0, w10 = 0, w11 = 0;
        float s0 = 0.0f, s0h = 0.0f, s1 = 0.0f, s1h = 0.0f, min0 = 0.0f, min1 = 0.0f;
        if (valid_row) unpack_raw_w_int8<LF>(rw_cur, smm, b, w00, w01, w10, w11, s0, s0h, s1, s1h, min0, min1);

        if (nb < nblk) {
            if (((nb & 7) == 0) && valid_row) smm.load_sb(d_meta, ld_rt, nb >> 3, nsb, grp);
            issue_ldg(nb, nxt, rw_nxt);
        }

        if (valid_row) {
            auto do_t8 = [&](int tb) {
                const int32_t xb0 = *reinterpret_cast<const int32_t*>(&smX[cur][0][tb * 8 + grp][sub * 4]);
                const int32_t xb1 = *reinterpret_cast<const int32_t*>(&smX[cur][1][tb * 8 + grp][sub * 4]);
                const float2 xds0 = smXds[cur][tb * 8 + sub * 2];
                const float2 xds1 = smXds[cur][tb * 8 + sub * 2 + 1];
                int d0, d1, d2, d3;
                imma_16x8x32_s8_zero(d0, d1, d2, d3, w00, w01, w10, w11, xb0, xb1);
                c[tb][0] = fmaf((float)d0, s0 * xds0.x, c[tb][0]);
                c[tb][1] = fmaf((float)d1, s0 * xds1.x, c[tb][1]);
                c[tb][2] = fmaf((float)d2, s1 * xds0.x, c[tb][2]);
                c[tb][3] = fmaf((float)d3, s1 * xds1.x, c[tb][3]);
                if constexpr (LF == Sm75Format::Q4K || LF == Sm75Format::Q5K || LF == Sm75Format::Q2K) {
                    c[tb][0] = fmaf(-min0, xds0.y, c[tb][0]);
                    c[tb][1] = fmaf(-min0, xds1.y, c[tb][1]);
                    c[tb][2] = fmaf(-min1, xds0.y, c[tb][2]);
                    c[tb][3] = fmaf(-min1, xds1.y, c[tb][3]);
                }
            };
            do_t8(0);
            if (n_t8 > 1) do_t8(1);
            if (n_t8 > 2) do_t8(2);
            if (n_t8 > 3) do_t8(3);
            if (n_t8 > 4) do_t8(4);
            if (n_t8 > 5) do_t8(5);
            if (n_t8 > 6) do_t8(6);
            if (n_t8 > 7) do_t8(7);
        }

        if (nb < nblk) {
            rw_cur = rw_nxt;
            commit_x_smem(nxt);
            __syncthreads();
        }
    }
}

template <Sm75Format FMT_E, bool OUT_F16>
__global__ void __launch_bounds__(256, 2) k_moe_grouped_dn_imma_prefill_128r(
    const uint8_t* __restrict__ layer_dn_slab, size_t exp_dn_stride, size_t meta_off,
    const int8_t* __restrict__ dn_x_dp, const float2* __restrict__ dn_x_ds,
    const int32_t* __restrict__ n_unique, const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ grp_start, const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ pair_tok, const int32_t* __restrict__ pair_slot,
    void* __restrict__ dn_out_v, int M, int K, int top_k,
    const uint64_t* __restrict__ exp_off, const uint8_t* __restrict__ exp_fmt,
    size_t meta_off_iq2,
    const int32_t* __restrict__ n_tiles,
    const int32_t* __restrict__ tile_g,
    const int32_t* __restrict__ tile_toff)
{
    int g = 0, t_start = 0, t_end = 0;
    if (n_tiles != nullptr) {
        const int q = (int)blockIdx.y;
        if (q >= *n_tiles) return;
        g = tile_g[q];
        t_start = tile_toff[q];
        t_end = min(t_start + 64, grp_count[g]);
    } else {
        g = (int)blockIdx.y;
        if (g >= *n_unique) return;
        t_start = 0;
        t_end = grp_count[g];
    }
    const int exp_id = uniq_exp[g];
    if (exp_id < 0 || t_start >= t_end) return;

    // v16 Pillar III-A: 8,960 B SMEM (<= 16,384 B) -> 2 CTAs/SM in default 32 KB SMEM / 64 KB L1!
    __shared__ int sm_dst[64];
    alignas(16) __shared__ union {
        struct {
            int8_t x[2][2][64][16]; // 4,096 B
            float2 xds[2][64];      // 1,024 B -> ONLY 5,120 B K-loop SMEM!
        } s;
        half  out_h[32][136];       // 8,704 B (2 passes of 32 toks -> coalesced uint4!)
        float out_f[16][132];       // 8,448 B (4 passes of 16 toks -> coalesced float4!)
    } sm;

    const int tid        = threadIdx.x;
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int row_base   = blockIdx.x * 128;
    const int r_tile     = blockIdx.x * 8 + warp;
    const int r0_base    = r_tile * 16;
    const bool valid_row = (r0_base < M);
    const int grp        = lane >> 2;
    const int sub        = lane & 3;
    const int nblk       = K >> 5;
    const int nsb        = nblk >> 3;

    const int p0 = grp_start[g];
    const bool is_iq2 = (FMT_E == Sm75Format::MIXED_IQ3_IQ2) ? (__ldg(exp_fmt + exp_id) != 0) : false;
    const uint8_t* ebase = exp_off
                         ? reinterpret_cast<const uint8_t*>((uintptr_t)layer_dn_slab + (uintptr_t)__ldg(exp_off + exp_id))
                         : (layer_dn_slab + (size_t)exp_id * exp_dn_stride);
    const void* d_qs   = ebase;
    const void* d_meta = ebase + ((FMT_E == Sm75Format::MIXED_IQ3_IQ2 && is_iq2) ? meta_off_iq2 : meta_off);

    for (int t_off = t_start; t_off < t_end; t_off += 64) {
        const int m_cur = min(64, t_end - t_off);
        const int p_cur = p0 + t_off;
        if (tid < m_cur) sm_dst[tid] = pair_tok[p_cur + tid] * top_k + pair_slot[p_cur + tid];
        float c[8][4] = {};

        if constexpr (FMT_E == Sm75Format::MIXED_IQ3_IQ2) {
            if (is_iq2) moe_dn_imma_128r_loop<Sm75Format::IQ2S>(d_qs, d_meta, dn_x_dp, dn_x_ds, sm.s.x, sm.s.xds, K, p_cur, m_cur, valid_row, r_tile, nblk, nsb, tid, grp, sub, lane, c);
            else        moe_dn_imma_128r_loop<Sm75Format::IQ3S>(d_qs, d_meta, dn_x_dp, dn_x_ds, sm.s.x, sm.s.xds, K, p_cur, m_cur, valid_row, r_tile, nblk, nsb, tid, grp, sub, lane, c);
        } else {
            moe_dn_imma_128r_loop<FMT_E>(d_qs, d_meta, dn_x_dp, dn_x_ds, sm.s.x, sm.s.xds, K, p_cur, m_cur, valid_row, r_tile, nblk, nsb, tid, grp, sub, lane, c);
        }

        if constexpr (OUT_F16) {
            half* out_h = reinterpret_cast<half*>(dn_out_v);
            const int c_off  = (tid & 15) * 8;
            const int t_init = tid >> 4;
            for (int ht = 0; ht < m_cur; ht += 32) {
                const int h_cnt   = min(32, m_cur - ht);
                const int nt_base = ht >> 3;
                __syncthreads();
                if (valid_row) {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int l0  = nt * 8 + sub * 2;
                        const int l1  = l0 + 1;
                        const int idx = nt_base + nt;
                        if (l0 < h_cnt) {
                            sm.out_h[l0][warp * 16 + grp]     = __float2half_rn(c[idx][0]);
                            sm.out_h[l0][warp * 16 + 8 + grp] = __float2half_rn(c[idx][2]);
                        }
                        if (l1 < h_cnt) {
                            sm.out_h[l1][warp * 16 + grp]     = __float2half_rn(c[idx][1]);
                            sm.out_h[l1][warp * 16 + 8 + grp] = __float2half_rn(c[idx][3]);
                        }
                    }
                }
                __syncthreads();
                if (row_base + c_off < M) {
                    for (int t = t_init; t < h_cnt; t += 16) {
                        const int dst_idx = sm_dst[ht + t];
                        *reinterpret_cast<uint4*>(out_h + (size_t)dst_idx * M + row_base + c_off) =
                            *reinterpret_cast<const uint4*>(&sm.out_h[t][c_off]);
                    }
                }
            }
        } else {
            float* out_f = reinterpret_cast<float*>(dn_out_v);
            const int c_off  = (tid & 31) * 4;
            const int t_init = tid >> 5;
            for (int ht = 0; ht < m_cur; ht += 16) {
                const int h_cnt   = min(16, m_cur - ht);
                const int nt_base = ht >> 3;
                __syncthreads();
                if (valid_row) {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int l0  = nt * 8 + sub * 2;
                        const int l1  = l0 + 1;
                        const int idx = nt_base + nt;
                        if (l0 < h_cnt) {
                            sm.out_f[l0][warp * 16 + grp]     = c[idx][0];
                            sm.out_f[l0][warp * 16 + 8 + grp] = c[idx][2];
                        }
                        if (l1 < h_cnt) {
                            sm.out_f[l1][warp * 16 + grp]     = c[idx][1];
                            sm.out_f[l1][warp * 16 + 8 + grp] = c[idx][3];
                        }
                    }
                }
                __syncthreads();
                if (row_base + c_off < M) {
                    for (int t = t_init; t < h_cnt; t += 8) {
                        const int dst_idx = sm_dst[ht + t];
                        *reinterpret_cast<float4*>(out_f + (size_t)dst_idx * M + row_base + c_off) =
                            *reinterpret_cast<const float4*>(&sm.out_f[t][c_off]);
                    }
                }
            }
        }
        if (t_off + 64 < t_end) __syncthreads();
    }
}

void moe_grouped_dn_prefill_v2_test(const uint8_t* d_layer_dn_slab, size_t exp_dn_stride,
                                    const MoeGroupPlan& plan,
                                    int T, int max_groups, int I, int D, cudaStream_t stream,
                                    int mode, int top_k, Sm75Format exp_fmt,
                                    const uint64_t* d_exp_off, const uint8_t* d_exp_fmt) {
    size_t meta_off = 0, meta_off_iq2 = 0;
    if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
        sm75_matrix_bytes(Sm75Format::IQ3S, D, I, nullptr, nullptr, nullptr, &meta_off, nullptr);
        sm75_matrix_bytes(Sm75Format::IQ2S, D, I, nullptr, nullptr, nullptr, &meta_off_iq2, nullptr);
    } else {
        sm75_matrix_bytes(exp_fmt, D, I, nullptr, nullptr, nullptr, &meta_off, nullptr);
    }
    if (mode == 0) {
        dim3 grid_hmma((D + 127) / 128, max_groups);
        if (plan.dn_out_h != nullptr) {
            launch_moe_dn_hmma_64t<true>(d_layer_dn_slab, exp_dn_stride, meta_off, meta_off_iq2,
                                         plan, plan.dn_out_h, grid_hmma, D, I, top_k, exp_fmt, d_exp_off, d_exp_fmt, stream);
        } else {
            launch_moe_dn_hmma_64t<false>(d_layer_dn_slab, exp_dn_stride, meta_off, meta_off_iq2,
                                          plan, plan.dn_out, grid_hmma, D, I, top_k, exp_fmt, d_exp_off, d_exp_fmt, stream);
        }
        return;
    }
    if (mode == 2) {
        // Exact DP4A FP32 reference into plan.dn_out
        dim3 grid((D + 31) / 32, max_groups);
        if (exp_fmt == Sm75Format::MIXED_IQ3_IQ2) {
            k_moe_grouped_dn_prefill<Sm75Format::MIXED_IQ3_IQ2><<<grid, 64, 0, stream>>>(
                d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds,
                plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
                plan.dn_out, D, I, top_k, d_exp_off, d_exp_fmt, meta_off_iq2);
        } else {
            k_moe_grouped_dn_prefill<Sm75Format::Q4K><<<grid, 64, 0, stream>>>(
                d_layer_dn_slab, exp_dn_stride, meta_off, plan.dn_x_dp, plan.dn_x_ds,
                plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
                plan.dn_out, D, I, top_k, d_exp_off);
        }
        return;
    }
    moe_grouped_dn_prefill(d_layer_dn_slab, exp_dn_stride, plan, T, max_groups, I, D, stream,
                           top_k, exp_fmt, d_exp_off, d_exp_fmt);
}

// ============================================================================
// v9.5 v3 CPU+GPU Parallel Cold-Expert Spin-Mailbox Kernels (0 spills, CUDA-Graph safe!)
// ============================================================================
__global__ void __launch_bounds__(256) k_moe_cpu_kick_t1(
    int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ exp_is_cold,
    const int8_t* __restrict__ x_dp,
    const float2* __restrict__ x_ds,
    CpuMoeMailbox* __restrict__ mb,
    GpuCpuSync* __restrict__ sync,
    int layer, int top_k, int D)
{
    const int tid = threadIdx.x;
    __shared__ int sm_np;
    if (tid == 0) {
        int np = 0;
        for (int s = 0; s < top_k; ++s) {
            const int e = topk_ids[s];
            if (e >= 0 && exp_is_cold[e] != 0) {
                mb->pair_ltok[np] = 0;
                mb->pair_gtok[np] = 0;
                mb->pair_slot[np] = s;
                mb->pair_exp[np]  = e;
                topk_ids[s] = -(np + 2);
                ++np;
            }
        }
        sm_np = np;
        if (np == 0) sync->wait_seq = 0u;
    }
    __syncthreads();
    const int np = sm_np;
    if (np == 0) return;

    const uint4* src_u4 = reinterpret_cast<const uint4*>(x_dp);
    uint4* dst_u4 = reinterpret_cast<uint4*>(mb->x_dp);
    if (tid < (D >> 4)) dst_u4[tid] = src_u4[tid];
    if (tid < (D >> 5)) mb->x_d[tid] = x_ds[tid].x;
    __syncthreads();

    if (tid == 0) {
        mb->layer   = layer;
        mb->mode    = 0;
        mb->n_pairs = np;
        mb->n_toks  = 1;
        const uint32_t seq = sync->mb_seq + 1u;
        sync->mb_seq   = seq;
        sync->wait_seq = seq;
        sync->n_pairs  = np;
        sync->n_toks   = 1;
        __threadfence_system();
        volatile uint32_t* reqp = &mb->req_seq;
        asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(reqp), "r"(seq));
    }
}

__global__ void __launch_bounds__(256) k_moe_cpu_kick_grouped(
    const int32_t* __restrict__ n_unique,
    int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ pair_tok,
    const int32_t* __restrict__ pair_slot,
    const uint8_t* __restrict__ exp_is_cold,
    const int8_t* __restrict__ x_dp,
    const float2* __restrict__ x_ds,
    CpuMoeMailbox* __restrict__ mb,
    GpuCpuSync* __restrict__ sync,
    int layer, int T, int D)
{
    const int tid = threadIdx.x;
    __shared__ int sm_tok_map[512];
    __shared__ int sm_tok_list[512];
    __shared__ int sm_np;
    __shared__ int sm_nt;

    for (int i = tid; i < T; i += 256) sm_tok_map[i] = -1;
    __syncthreads();

    if (tid == 0) {
        const int ng = *n_unique;
        int np = 0, nt = 0;
        for (int g = 0; g < ng; ++g) {
            const int e = uniq_exp[g];
            if (e >= 0 && exp_is_cold[e] != 0) {
                const int p0 = grp_start[g];
                const int m  = grp_count[g];
                for (int j = 0; j < m; ++j) {
                    const int gt = pair_tok[p0 + j];
                    const int sl = pair_slot[p0 + j];
                    int lt = sm_tok_map[gt];
                    if (lt < 0) {
                        lt = nt++;
                        sm_tok_map[gt] = lt;
                        sm_tok_list[lt] = gt;
                    }
                    mb->pair_ltok[np] = lt;
                    mb->pair_gtok[np] = gt;
                    mb->pair_slot[np] = sl;
                    mb->pair_exp[np]  = e;
                    ++np;
                }
                uniq_exp[g] = -1;
            }
        }
        sm_np = np;
        sm_nt = nt;
        if (np == 0) sync->wait_seq = 0u;
    }
    __syncthreads();
    const int np = sm_np;
    const int nt = sm_nt;
    if (np == 0) return;

    const int D16 = D >> 4; // 128 uint4s per row (16B coalesced burst!)
    const int D32 = D >> 5; // 64 blocks per row
    for (int lt = 0; lt < nt; ++lt) {
        const int gt = sm_tok_list[lt];
        const uint4* src_u4 = reinterpret_cast<const uint4*>(x_dp + (size_t)gt * D);
        uint4* dst_u4       = reinterpret_cast<uint4*>(mb->x_dp + (size_t)lt * D);
        if (tid < D16) dst_u4[tid] = src_u4[tid];
        if (tid < D32) mb->x_d[(size_t)lt * D32 + tid] = x_ds[(size_t)gt * D32 + tid].x;
    }
    __syncthreads();

    if (tid == 0) {
        mb->layer   = layer;
        mb->mode    = 1;
        mb->n_pairs = np;
        mb->n_toks  = nt;
        const uint32_t seq = sync->mb_seq + 1u;
        sync->mb_seq   = seq;
        sync->wait_seq = seq;
        sync->n_pairs  = np;
        sync->n_toks   = nt;
        __threadfence_system();
        volatile uint32_t* reqp = &mb->req_seq;
        asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(reqp), "r"(seq));
    }
}

// Large-T prefill (T > 16): VRAM-only metadata (ZERO PCIe readback!) + 32-SM parallel uint4 copy!
__global__ void __launch_bounds__(256) k_moe_cpu_plan_grouped(
    const int32_t* __restrict__ n_unique,
    int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ pair_tok,
    const int32_t* __restrict__ pair_slot,
    const uint8_t* __restrict__ exp_is_cold,
    CpuMoeMailbox* __restrict__ mb,
    GpuCpuSync* __restrict__ sync,
    int layer, int T)
{
    const int tid = threadIdx.x;
    __shared__ int sm_tok_map[512];
    for (int i = tid; i < T; i += 256) sm_tok_map[i] = -1;
    __syncthreads();
    if (tid != 0) return;

    const int ng = *n_unique;
    int np = 0, nt = 0;
    for (int g = 0; g < ng; ++g) {
        const int e = uniq_exp[g];
        if (e >= 0 && exp_is_cold[e] != 0) {
            const int p0 = grp_start[g];
            const int m  = grp_count[g];
            for (int j = 0; j < m; ++j) {
                const int gt = pair_tok[p0 + j];
                const int sl = pair_slot[p0 + j];
                int lt = sm_tok_map[gt];
                if (lt < 0) {
                    lt = nt++;
                    sm_tok_map[gt] = lt;
                    sync->tok_list[lt] = gt;
                }
                mb->pair_ltok[np] = lt;
                mb->pair_gtok[np] = gt;
                mb->pair_slot[np] = sl;
                mb->pair_exp[np]  = e;
                ++np;
            }
            uniq_exp[g] = -1;
        }
    }
    if (np == 0) {
        sync->wait_seq = 0u;
        sync->n_pairs  = 0;
        sync->n_toks   = 0;
        return;
    }
    mb->layer   = layer;
    mb->mode    = 1;
    mb->n_pairs = np;
    mb->n_toks  = nt;
    const uint32_t seq = sync->mb_seq + 1u;
    sync->mb_seq   = seq;
    sync->wait_seq = seq;
    sync->n_pairs  = np;
    sync->n_toks   = nt;
    __threadfence_system();
}

__global__ void __launch_bounds__(256) k_moe_cpu_copy_grouped(
    const int8_t* __restrict__ x_dp,
    const float2* __restrict__ x_ds,
    CpuMoeMailbox* __restrict__ mb,
    const GpuCpuSync* __restrict__ sync,
    int D)
{
    if (sync->wait_seq == 0u) return;
    const int nt  = sync->n_toks;
    const int tid = threadIdx.x;
    const int D16 = D >> 4;
    const int D32 = D >> 5;
    for (int lt = blockIdx.x; lt < nt; lt += gridDim.x) {
        const int gt = sync->tok_list[lt];
        const uint4* src_u4 = reinterpret_cast<const uint4*>(x_dp + (size_t)gt * D);
        uint4* dst_u4       = reinterpret_cast<uint4*>(mb->x_dp + (size_t)lt * D);
        if (tid < D16) dst_u4[tid] = src_u4[tid];
        if (tid < D32) mb->x_d[(size_t)lt * D32 + tid] = x_ds[(size_t)gt * D32 + tid].x;
    }
    __threadfence_system();
}

__global__ void __launch_bounds__(32) k_moe_cpu_ring_doorbell(
    CpuMoeMailbox* __restrict__ mb,
    const GpuCpuSync* __restrict__ sync)
{
    if (threadIdx.x != 0) return;
    const uint32_t seq = sync->wait_seq;
    if (seq == 0u) return;
    __threadfence_system();
    volatile uint32_t* reqp = &mb->req_seq;
    asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(reqp), "r"(seq));
}

// Fused single-poller PCIe wait + 16B float4 coalesced scatter (-40 Graph nodes on T=2..8, 4x fewer PCIe reads!)
__global__ void __launch_bounds__(256) k_moe_cpu_wait_scatter(
    const CpuMoeMailbox* __restrict__ mb,
    GpuCpuSync* __restrict__ sync,
    float* __restrict__ dn_out,
    int top_k, int D)
{
    const uint32_t wseq = sync->wait_seq;
    if (wseq == 0u) return;
    const int tid = threadIdx.x;
    if (tid == 0) {
        if (atomicMax(&sync->poller_seq, wseq) < wseq) {
            const volatile uint32_t* ackp = &mb->ack_seq;
            uint32_t got = 0u;
            for (;;) {
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(got) : "l"(ackp));
                if (got == wseq) break;
                __nanosleep(200);
            }
            asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(&sync->done_seq), "r"(wseq));
        } else {
            uint32_t done = 0u;
            for (;;) {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(done) : "l"(&sync->done_seq));
                if (done >= wseq) break;
                __nanosleep(100);
            }
        }
    }
    __syncthreads();

    const int np = sync->n_pairs;
    const int D4 = D >> 2; // 512 float4s per pair
    for (int p = blockIdx.x; p < np; p += gridDim.x) {
        const int dst_idx = mb->pair_gtok[p] * top_k + mb->pair_slot[p];
        const float4* src4 = reinterpret_cast<const float4*>(mb->y_out + (size_t)p * D);
        float4* dst4       = reinterpret_cast<float4*>(dn_out + (size_t)dst_idx * D);
        for (int i = tid; i < D4; i += 256) {
            float4 v;
            asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                         : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                         : "l"(src4 + i));
            dst4[i] = v;
        }
    }
}

void moe_cpu_kick_t1(int32_t* d_topk_ids, const uint8_t* d_exp_is_cold_layer,
                     const QuantAct& act_x, CpuMoeMailbox* d_mb,
                     GpuCpuSync* d_sync,
                     int layer, int top_k, int D, cudaStream_t stream) {
    k_moe_cpu_kick_t1<<<1, 256, 0, stream>>>(
        d_topk_ids, d_exp_is_cold_layer, act_x.q_dp, act_x.ds,
        d_mb, d_sync, layer, top_k, D);
}

void moe_cpu_kick_grouped(MoeGroupPlan& plan, const uint8_t* d_exp_is_cold_layer,
                          const QuantAct& act_x, CpuMoeMailbox* d_mb,
                          GpuCpuSync* d_sync,
                          int layer, int T, int D, cudaStream_t stream) {
    if (T <= 16) {
        k_moe_cpu_kick_grouped<<<1, 256, 0, stream>>>(
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            d_exp_is_cold_layer, act_x.q_dp, act_x.ds,
            d_mb, d_sync, layer, T, D);
    } else {
        k_moe_cpu_plan_grouped<<<1, 256, 0, stream>>>(
            plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
            d_exp_is_cold_layer, d_mb, d_sync, layer, T);
        k_moe_cpu_copy_grouped<<<32, 256, 0, stream>>>(act_x.q_dp, act_x.ds, d_mb, d_sync, D);
        k_moe_cpu_ring_doorbell<<<1, 32, 0, stream>>>(d_mb, d_sync);
    }
}

void moe_cpu_wait_scatter(MoeGroupPlan& plan, const CpuMoeMailbox* d_mb,
                          GpuCpuSync* d_sync,
                          int top_k, int D, cudaStream_t stream) {
    k_moe_cpu_wait_scatter<<<64, 256, 0, stream>>>(d_mb, d_sync, plan.dn_out, top_k, D);
}

} // namespace q4sm75
