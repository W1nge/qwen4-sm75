#include "dflash2_sm75.hpp"
#include "arch_mma.cuh"
#include "gguf.hpp"

#include <cuda_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <unordered_map>

namespace q4sm75 {

namespace {

#define DF2_CK(x, msg) do { cudaError_t _e = (x); if (_e != cudaSuccess) { err = std::string("dflash2: ") + (msg) + ": " + cudaGetErrorString(_e); return false; } } while(0)

static inline size_t df2_align256(size_t n) { return (n + 255) & ~size_t(255); }

struct Df2AllocCursor {
    size_t pos = 0;
    uint8_t* base = nullptr;
    template <class T> T* take(size_t count) {
        size_t off = df2_align256(pos);
        pos = off + count * sizeof(T);
        return base ? reinterpret_cast<T*>(base + off) : nullptr;
    }
};

constexpr int kDf2AttnChunks = 32;
constexpr int kDf2TopBlocks  = 272; // 4 x 68 SMs = exact 4.000 waves on TU102 (RTX 2080 Ti)
constexpr int kDf2TopBlocksMax = 680; // up to 4 x 170 SMs (RTX 5090)!
static int g_df2_top_blocks  = kDf2TopBlocks;
constexpr int kCoreVocabBase = 151936;
constexpr int kCoreSpecStart = 248040;
constexpr int kCoreSpecCount = 64;
constexpr int kCoreVocabTot  = kCoreVocabBase + kCoreSpecCount; // 152,000
constexpr float kNegInf      = -1e30f;

// ============================================================================
// Device Helpers
// ============================================================================
__device__ __forceinline__ float df2_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ void df2_warp_quantize_32(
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

    if (write_tc) {
        uint32_t b0 = (uint32_t)(uint8_t)q8;
        uint32_t b1 = (uint32_t)(uint8_t)__shfl_down_sync(0xFFFFFFFFu, (int)q8, 1);
        uint32_t b2 = (uint32_t)(uint8_t)__shfl_down_sync(0xFFFFFFFFu, (int)q8, 2);
        uint32_t b3 = (uint32_t)(uint8_t)__shfl_down_sync(0xFFFFFFFFu, (int)q8, 3);
        if ((lane & 3) == 0) {
            uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            const int half_k  = lane >> 4;
            const int sub     = (lane >> 2) & 3;
            const int t_tile  = t >> 3;
            const int t_in    = t & 7;
            int32_t* base = q_tc + ((size_t)t_tile * (2 * nblk) + (2 * b + half_k)) * 32;
            base[t_in * 4 + sub] = (int32_t)packed;
            if (t == T - 1 && (T & 7) != 0) {
                for (int z = t_in + 1; z < 8; ++z) base[z * 4 + sub] = 0;
            }
        }
    }
}

__device__ __forceinline__ void df2_sincos_rope(int pos, int i64, const double* __restrict__ inv_tab, float& c, float& s) {
    constexpr double two_pi = 6.283185307179586476925286766559;
    double ang = (double)pos * inv_tab[i64];
    ang -= two_pi * rint(ang / two_pi);
    sincosf((float)ang, &s, &c);
}

// ============================================================================
// 1. RMSNorm + SM75 Quantize (for context hidden_norm and block init!)
// ============================================================================
__global__ void __launch_bounds__(256) k_df2_rms_quant(
    const float* __restrict__ x, const float* __restrict__ gamma, float* __restrict__ xn,
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    int T, int N, float eps, bool write_tc, int SK)
{
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = N >> 5;
    const size_t slice_n = (size_t)T * N;

    __shared__ float red[8];
    float v[8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int blk = warp + j * 8;
        v[j] = 0.0f;
        if (blk < nb) {
            const size_t off = (size_t)r * N + blk * 32 + lane;
            float val = x[off];
            for (int sk = 1; sk < SK; ++sk) val += x[(size_t)sk * slice_n + off];
            v[j] = val;
            ss += val * val;
        }
    }
    ss = df2_warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    const float scale = rsqrtf(tot / (float)N + eps);

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int blk = warp + j * 8;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            const float y = v[j] * scale * gamma[c];
            if (xn) xn[(size_t)r * N + c] = y;
            df2_warp_quantize_32(y, r, blk, N, T, q_dp, q_tc, ds, write_tc);
        }
    }
}

// Fused block start: row 0 = anchor_emb, rows 1..7 = mask_emb -> d_h, plus layer-0 input_layernorm -> d_xn & qa_blk!
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(256, 2) k_df2_init_block_rms_quant(
#else
__global__ void __launch_bounds__(256) k_df2_init_block_rms_quant(
#endif
    const float* __restrict__ anchor_emb, const float* __restrict__ mask_emb,
    const float* __restrict__ gamma, float* __restrict__ h_out, float* __restrict__ xn_out,
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    int N, float eps)
{
    const int r = blockIdx.x; // 0..7
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = N >> 5;
    const float* src = (r == 0) ? anchor_emb : mask_emb;

    __shared__ float red[8];
    float v[8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int blk = warp + j * 8;
        v[j] = 0.0f;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            float val = src[c];
            h_out[(size_t)r * N + c] = val;
            v[j] = val;
            ss += val * val;
        }
    }
    ss = df2_warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    const float scale = rsqrtf(tot / (float)N + eps);

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int blk = warp + j * 8;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            const float y = v[j] * scale * gamma[c];
            xn_out[(size_t)r * N + c] = y;
            df2_warp_quantize_32(y, r, blk, N, 8, q_dp, q_tc, ds, true);
        }
    }
}

// ============================================================================
// 2. Dynamic 2-Tap Grouped Conv + Quantize (pre-conv) and Finish Conv + Residual + RMSNorm + Quant
// ============================================================================
__global__ void __launch_bounds__(256) k_df2_conv_quant(
    const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride, int sk_dyn,
    const float* __restrict__ base, int N, int group,
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds, int T)
{
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int blk = blockIdx.x * 8 + (tid >> 5);
    const int lane = tid & 31;
    if (blk * 32 >= N) return;
    const int groups = N / group;
    const int cg_base = (blockIdx.x * 256) / group; // 16 groups per block!
    const size_t dyn_slice = (size_t)T * dyn_stride;

    __shared__ float sm_dyn[2][16];
    if (tid < 32) {
        const int o = tid >> 4;
        const int lg = tid & 15;
        if (b - o >= 0) {
            const size_t doff = (size_t)b * dyn_stride + o * groups + cg_base + lg;
            float dv = __ldg(dyn + doff);
            for (int sk = 1; sk < sk_dyn; ++sk) dv += __ldg(dyn + (size_t)sk * dyn_slice + doff);
            sm_dyn[o][lg] = dv;
        } else {
            sm_dyn[o][lg] = 0.0f;
        }
    }
    __syncthreads();

    const int c = blk * 32 + lane;
    const int lg = (c / group) - cg_base;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        if (b - o >= 0) {
            const float k = __ldg(base + o * N + c) + sm_dyn[o][lg];
            acc = fmaf(k, __ldg(x + (size_t)(b - o) * N + c), acc);
        }
    }
    df2_warp_quantize_32(acc, b, blk, N, T, q_dp, q_tc, ds, true);
}

__global__ void __launch_bounds__(256) k_df2_conv_rms_quant(
    const float* __restrict__ x, int sk_x, const float* __restrict__ dyn_base, int dyn_off, int dyn_stride, int sk_dyn,
    const float* __restrict__ base_post, float* __restrict__ h,
    const float* __restrict__ gamma, float* __restrict__ out_norm,
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    int N, int group, float eps, int quant_mode) // 0=none, 1=all 8 rows, 2=rows 1..7 shifted to 0..6 (T=7)!
{
    const int b = blockIdx.x; // 0..7
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = N >> 5;
    const int groups = N / group; // 128
    const size_t x_slice = (size_t)8 * N;
    const size_t dyn_slice = (size_t)8 * dyn_stride;

    // 256 threads cooperatively reduce all 2 x 128 dynamic conv weights ONCE (16x fewer global loads!)
    __shared__ float sm_dyn[2][128];
    {
        const int o0 = tid >> 7;   // 0 or 1
        const int g0 = tid & 127;  // 0..127
        if (b - o0 >= 0) {
            const size_t doff = (size_t)b * dyn_stride + dyn_off + o0 * groups + g0;
            float dv = __ldg(dyn_base + doff);
            for (int sk = 1; sk < sk_dyn; ++sk) dv += __ldg(dyn_base + (size_t)sk * dyn_slice + doff);
            sm_dyn[o0][g0] = dv;
        } else {
            sm_dyn[o0][g0] = 0.0f;
        }
    }
    __shared__ float red[8];
    __syncthreads();

    float v[8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int blk = warp + j * 8;
        v[j] = 0.0f;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            const int cg = c / group;
            float acc = 0.0f;
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                if (b - o >= 0) {
                    const float k = __ldg(base_post + o * N + c) + sm_dyn[o][cg];
                    const size_t xoff = (size_t)(b - o) * N + c;
                    float xv = __ldg(x + xoff);
                    for (int sk = 1; sk < sk_x; ++sk) xv += __ldg(x + (size_t)sk * x_slice + xoff);
                    acc = fmaf(k, xv, acc);
                }
            }
            const float hv = h[(size_t)b * N + c] + acc;
            h[(size_t)b * N + c] = hv;
            v[j] = hv;
            ss += hv * hv;
        }
    }
    ss = df2_warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    const float scale = rsqrtf(tot / (float)N + eps);

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int blk = warp + j * 8;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            const float y = v[j] * scale * __ldg(gamma + c);
            if (out_norm) out_norm[(size_t)b * N + c] = y;
            if (quant_mode == 1) {
                df2_warp_quantize_32(y, b, blk, N, 8, q_dp, q_tc, ds, true);
            } else if (quant_mode == 2 && b >= 1) {
                df2_warp_quantize_32(y, b - 1, blk, N, 7, q_dp, q_tc, ds, true);
            }
        }
    }
}

// High-occupancy 64-block RMSNorm + Quant (paired with df2_mat_conv_res_q4_0_t8!)
// Grid: (N/256=8, n_rows=8 or 7), Block: 256 (8 warps = 8 quant blocks of 32 = 256 ch!)
__global__ void __launch_bounds__(256) k_df2_rms_quant_hiocc(
    const float* __restrict__ d_h, const float* __restrict__ d_ss_part,
    const float* __restrict__ gamma, float* __restrict__ out_norm,
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    int N, float eps, int row_shift) // row_shift=0 -> rows 0..7 (T=8); row_shift=1 -> rows 1..7 shifted to 0..6 (T=7)
{
    const int out_row = blockIdx.y;
    const int b       = out_row + row_shift;
    const int T_out   = (row_shift == 0) ? 8 : 7;
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int blk     = blockIdx.x * 8 + warp;
    const int c       = blk * 32 + lane;

    __shared__ float sm_red[4];
    if (tid < 128) {
        float s = __ldg(d_ss_part + b * 128 + tid);
        s = df2_warp_sum(s);
        if (lane == 0) sm_red[warp] = s;
    }
    __syncthreads();
    const float tot = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
    const float scale = rsqrtf(tot * (1.0f / (float)N) + eps);

    if (c < N) {
        const float y = __ldg(d_h + (size_t)b * N + c) * scale * __ldg(gamma + c);
        if (out_norm) out_norm[(size_t)b * N + c] = y;
        df2_warp_quantize_32(y, out_row, blk, N, T_out, q_dp, q_tc, ds, true);
    }
}

struct Df2KvPtrs {
    const float* gk[5];
    half* kr[5];
    half* vr[5];
};

// Batched 5-layer Context KV Ring Write (collapses 5 serial launches into 1 high-occupancy kernel!)
// Grid: (n_ctx, NKV=2, L=5), Block: 128
__global__ void __launch_bounds__(128) k_df2_kv_ring_all5(
    const float* __restrict__ ctx_kv, int n_ctx, int sk_kv, Df2KvPtrs ptrs,
    const int32_t* __restrict__ meta, const double* __restrict__ rope_inv,
    int64_t* __restrict__ tag, int ring_slots, int nkv, int L, float eps)
{
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int l = blockIdx.z;
    const int d = threadIdx.x; // 0..127
    const int kv_dim = nkv * 128;
    const int row_stride = L * 2 * kv_dim;
    const size_t slice_n = (size_t)n_ctx * row_stride;

    __shared__ float red[4];
    __shared__ float y[128];

    const float* gk_l = (l == 0) ? ptrs.gk[0] : (l == 1) ? ptrs.gk[1] : (l == 2) ? ptrs.gk[2] : (l == 3) ? ptrs.gk[3] : ptrs.gk[4];
    half*        kr_l = (l == 0) ? ptrs.kr[0] : (l == 1) ? ptrs.kr[1] : (l == 2) ? ptrs.kr[2] : (l == 3) ? ptrs.kr[3] : ptrs.kr[4];
    half*        vr_l = (l == 0) ? ptrs.vr[0] : (l == 1) ? ptrs.vr[1] : (l == 2) ? ptrs.vr[2] : (l == 3) ? ptrs.vr[3] : ptrs.vr[4];

    const size_t base_l = (size_t)r * row_stride + (size_t)l * (2 * kv_dim);
    const size_t koff = base_l + h * 128 + d;
    float x = ctx_kv[koff];
    for (int sk = 1; sk < sk_kv; ++sk) x += ctx_kv[(size_t)sk * slice_n + koff];
    float ss = df2_warp_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / 128.0f) + eps) * gk_l[d];
    y[d] = v;
    __syncthreads();

    const int pos = meta[0] + r;
    const int slot = pos % ring_slots;
    float c, sn;
    df2_sincos_rope(pos, d & 63, rope_inv, c, sn);
    const float krot = (d < 64) ? (v * c - y[d + 64] * sn) : (v * c + y[d - 64] * sn);

    const size_t voff = base_l + kv_dim + h * 128 + d;
    float vv = ctx_kv[voff];
    for (int sk = 1; sk < sk_kv; ++sk) vv += ctx_kv[(size_t)sk * slice_n + voff];

    const size_t at = ((size_t)h * ring_slots + slot) * 128 + d;
    kr_l[at] = __float2half(krot);
    vr_l[at] = __float2half(vv);
    if (tag && l == 0 && h == 0 && d == 0) {
        tag[slot] = ((int64_t)meta[3] << 32) | (int64_t)pos;
    }
}

// ============================================================================
// 3. Context KV Ring Write (K RMSNorm + Neox RoPE + V copy + ring tag)
//    Reads fused d_ctx_kv [n_ctx, 512] where [0..255]=K, [256..511]=V!
// ============================================================================
__global__ void __launch_bounds__(128) k_df2_kv_ring(
    const float* __restrict__ ctx_kv, int n_ctx, int sk_kv, const float* __restrict__ gk,
    const int32_t* __restrict__ meta, const double* __restrict__ rope_inv,
    half* __restrict__ kring, half* __restrict__ vring, int64_t* __restrict__ tag,
    int ring_slots, int nkv, float eps)
{
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    const int kv_dim = nkv * 128;
    const size_t slice_n = (size_t)n_ctx * (2 * kv_dim);

    __shared__ float red[4];
    __shared__ float y[128];

    const size_t koff = (size_t)r * (2 * kv_dim) + h * 128 + d;
    float x = ctx_kv[koff];
    for (int sk = 1; sk < sk_kv; ++sk) x += ctx_kv[(size_t)sk * slice_n + koff];
    float ss = df2_warp_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / 128.0f) + eps) * gk[d];
    y[d] = v;
    __syncthreads();

    const int pos = meta[0] + r;
    const int slot = pos % ring_slots;
    float c, sn;
    df2_sincos_rope(pos, d & 63, rope_inv, c, sn);
    const float krot = (d < 64) ? (v * c - y[d + 64] * sn) : (v * c + y[d - 64] * sn);

    const size_t voff = (size_t)r * (2 * kv_dim) + kv_dim + h * 128 + d;
    float vv = ctx_kv[voff];
    for (int sk = 1; sk < sk_kv; ++sk) vv += ctx_kv[(size_t)sk * slice_n + voff];

    const size_t at = ((size_t)h * ring_slots + slot) * 128 + d;
    kring[at] = __float2half(krot);
    vring[at] = __float2half(vv);
    if (tag && h == 0 && d == 0) {
        tag[slot] = ((int64_t)meta[3] << 32) | (int64_t)pos;
    }
}

// ============================================================================
// 4. Block Q/K RMSNorm + Neox RoPE + V contiguous extract -> DIRECT FP16!
//    Reads fused d_qkv [8, 2560]: [0..2047]=Q, [2048..2303]=K, [2304..2559]=V!
// ============================================================================
__global__ void __launch_bounds__(128) k_df2_norm_rope_qkv_blk(
    const float* __restrict__ qkv, const float* __restrict__ gq, const float* __restrict__ gk,
    const int32_t* __restrict__ meta, const double* __restrict__ rope_inv,
    half* __restrict__ qn, half* __restrict__ kblk, half* __restrict__ vblk,
    int nh, int nkv, float eps)
{
    const int r = blockIdx.x;  // 0..7
    const int hh = blockIdx.y; // 0..nh+nkv-1
    const int d = threadIdx.x; // 0..127
    const int q_dim = nh * 128;
    const int kv_dim = nkv * 128;
    const int stride = q_dim + 2 * kv_dim;
    const bool is_q = (hh < nh);
    const int h = is_q ? hh : (hh - nh);

    __shared__ float red[4];
    __shared__ float y[128];

    const float x = is_q ? qkv[(size_t)r * stride + h * 128 + d]
                         : qkv[(size_t)r * stride + q_dim + h * 128 + d];
    const float* gamma = is_q ? gq : gk;
    float ss = df2_warp_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / 128.0f) + eps) * gamma[d];
    y[d] = v;
    __syncthreads();

    const int pos = meta[1] + r;
    float c, sn;
    df2_sincos_rope(pos, d & 63, rope_inv, c, sn);
    const float rot = (d < 64) ? (v * c - y[d + 64] * sn) : (v * c + y[d - 64] * sn);

    if (is_q) {
        // Pre-scale Q by 1/sqrt(128) right here so attn_split loads raw FP16 directly into SMEM!
        qn[((size_t)r * nh + h) * 128 + d] = __float2half(rot * 0.08838834764831844f);
    } else {
        kblk[((size_t)r * nkv + h) * 128 + d] = __float2half(rot);
        vblk[((size_t)r * nkv + h) * 128 + d] = __float2half(qkv[(size_t)r * stride + q_dim + kv_dim + h * 128 + d]);
    }
}

// ============================================================================
// 5. Odyssey Canto IV: 64-CTA 4-Warp (64x KV Reuse, 0 KV Re-Read!), Tile-Aligned,
//    Direct-FP16, Full-Rate 107.6 TF HMMA.1688.F16 P@V + 0-ULP skip_pv FlashDecoding!
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(128, 3) k_df2_attn_split(
#else
__global__ void __launch_bounds__(128) k_df2_attn_split(
#endif
    const half* __restrict__ qn,
    const half* __restrict__ kring, const half* __restrict__ vring,
    const half* __restrict__ kblk,  const half* __restrict__ vblk,
    const int64_t* __restrict__ tag, const int32_t* __restrict__ meta,
    float* __restrict__ part,
    int ring_slots, int window, int nh, int nkv)
{
    const int kvh   = blockIdx.x;        // 0..1
    const int chunk = blockIdx.y;        // 0..31
    const int tid   = threadIdx.x;       // 0..127
    const int warp  = tid >> 5;          // 0..3
    const int lane  = tid & 31;          // 0..31
    const int grp   = lane >> 2;         // 0..7 -> block row r!
    const int pair  = lane & 3;          // 0..3
    const int h0    = kvh * 8 + warp * 2;
    const int h1    = h0 + 1;

    const int s = meta[1]; // anchor_pos
    const int64_t ep = (int64_t)meta[3] << 32;
    const int lo = (s - (window - 1) > 0) ? (s - (window - 1)) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + 8;

    // 16-key tile-aligned chunk boundaries -> ZERO misaligned partial tiles on short contexts!
    const int ntiles  = (nkeys + 15) >> 4;
    const int t_per_c = (ntiles + kDf2AttnChunks - 1) / kDf2AttnChunks;
    const int k_begin = chunk * t_per_c * 16;
    const int k_end   = min(k_begin + t_per_c * 16, nkeys);

    if (k_begin >= nkeys) {
        if (pair == 0) {
            float* pr0 = part + (((size_t)chunk * nh + h0) * 8 + grp) * 132;
            float* pr1 = part + (((size_t)chunk * nh + h1) * 8 + grp) * 132;
            pr0[0] = kNegInf; pr0[1] = 0.0f;
            pr1[0] = kNegInf; pr1[1] = 0.0f;
        }
        return;
    }

    alignas(16) __shared__ union {
        half q[64][136]; // 17,408 B (4 warps x 16 rows, staged once -> pinned in regs!)
        struct {
            half k[16][136]; // 4,352 B
            half v[16][136]; // 4,352 B -> 8,704 B
        } kv;
    } sm;
    __shared__ uint8_t smValid[16];

    // 1. Direct FP16 load & pin Q[16 rows, 128] in registers via ldmatrix.m8n8.x2 (pre-scaled!)
#pragma unroll
    for (int qr = 0; qr < 16; ++qr) {
        const int hh = (qr < 8) ? h0 : h1;
        const int rr = qr & 7;
        *reinterpret_cast<uint2*>(&sm.q[warp * 16 + qr][lane * 4]) =
            __ldg(reinterpret_cast<const uint2*>(qn + ((size_t)rr * nh + hh) * 128 + lane * 4));
    }
    __syncwarp();
    uint32_t qa0[16], qa1[16];
#pragma unroll
    for (int kd = 0; kd < 16; ++kd) {
        uint32_t aq = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.q[warp * 16 + (lane & 15)][kd * 8]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(qa0[kd]), "=r"(qa1[kd]) : "r"(aq));
    }
    __syncthreads();

    uint32_t o0[16] = {}; // half2 packed -> 32 regs total (half of v13's 64 FP32 regs!)
    uint32_t o1[16] = {};
    float m0 = kNegInf, l0 = 0.0f;
    float m1 = kNegInf, l1 = 0.0f;
    const int vr0 = lane & 7;
    const int vc0 = (lane >> 3) * 8;

    for (int k0 = k_begin; k0 < k_end; k0 += 16) {
        const int tile_n = min(16, k_end - k0);
        // 4 warps cooperatively load 16 KV positions (4 rows/warp x direct FP16 uint2!)
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            const int t = warp * 4 + ki;
            if (t < tile_n) {
                const int k = k0 + t;
                if (k < nctx) {
                    const int slot = (lo + k) % ring_slots;
                    const size_t off = ((size_t)kvh * ring_slots + slot) * 128 + lane * 4;
                    *reinterpret_cast<uint2*>(&sm.kv.k[t][lane * 4]) = __ldg(reinterpret_cast<const uint2*>(kring + off));
                    *reinterpret_cast<uint2*>(&sm.kv.v[t][lane * 4]) = __ldg(reinterpret_cast<const uint2*>(vring + off));
                } else {
                    const int bk = k - nctx;
                    const size_t off = ((size_t)bk * nkv + kvh) * 128 + lane * 4;
                    *reinterpret_cast<uint2*>(&sm.kv.k[t][lane * 4]) = __ldg(reinterpret_cast<const uint2*>(kblk + off));
                    *reinterpret_cast<uint2*>(&sm.kv.v[t][lane * 4]) = __ldg(reinterpret_cast<const uint2*>(vblk + off));
                }
            } else {
                *reinterpret_cast<uint2*>(&sm.kv.k[t][lane * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sm.kv.v[t][lane * 4]) = make_uint2(0u, 0u);
            }
        }
        if (warp == 0 && lane < 16) {
            if (lane < tile_n) {
                const int k = k0 + lane;
                if (k < nctx) {
                    const int pos_k = lo + k;
                    smValid[lane] = (tag[pos_k % ring_slots] == (ep | (int64_t)pos_k)) ? 1 : 0;
                } else {
                    smValid[lane] = 1;
                }
            } else {
                smValid[lane] = 0;
            }
        }
        __syncthreads();

        // 2. Q @ K^T [16x16] via HMMA.16816.F32 on sm_80+ (2x fewer insns!) / HMMA.1688.F32 on sm_75
        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
        for (int kd2 = 0; kd2 < 8; ++kd2) {
            uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
            uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.kv.k[lane & 15][kd2 * 16 + ((lane >> 4) * 8)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(kb0_0), "=r"(kb1_0), "=r"(kb0_1), "=r"(kb1_1) : "r"(ak));
            hmma_16x8x16_f32(s00, s01, s02, s03, qa0[kd2 * 2], qa1[kd2 * 2], qa0[kd2 * 2 + 1], qa1[kd2 * 2 + 1], kb0_0, kb0_1);
            hmma_16x8x16_f32(s10, s11, s12, s13, qa0[kd2 * 2], qa1[kd2 * 2], qa0[kd2 * 2 + 1], qa1[kd2 * 2 + 1], kb1_0, kb1_1);
        }
#else
#pragma unroll
        for (int kd = 0; kd < 16; ++kd) {
            uint32_t kb0, kb1;
            uint32_t ak = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.kv.k[lane & 15][kd * 8]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(kb0), "=r"(kb1) : "r"(ak));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                         : "=f"(s00), "=f"(s01), "=f"(s02), "=f"(s03)
                         : "r"(qa0[kd]), "r"(qa1[kd]), "r"(kb0), "f"(s00), "f"(s01), "f"(s02), "f"(s03));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                         : "=f"(s10), "=f"(s11), "=f"(s12), "=f"(s13)
                         : "r"(qa0[kd]), "r"(qa1[kd]), "r"(kb1), "f"(s10), "f"(s11), "f"(s12), "f"(s13));
        }
#endif

        // 3. Causal + sliding-window + ring-tag mask
        auto is_ok = [&](int t) -> bool {
            if (t >= tile_n || smValid[t] == 0) return false;
            const int k = k0 + t;
            return (k < nctx) ? (lo + k > s + grp - window) : ((k - nctx) <= grp);
        };
        const bool ok0 = is_ok(pair * 2);
        const bool ok1 = is_ok(pair * 2 + 1);
        const bool ok2 = is_ok(8 + pair * 2);
        const bool ok3 = is_ok(8 + pair * 2 + 1);
        if (!ok0) { s00 = kNegInf; s02 = kNegInf; }
        if (!ok1) { s01 = kNegInf; s03 = kNegInf; }
        if (!ok2) { s10 = kNegInf; s12 = kNegInf; }
        if (!ok3) { s11 = kNegInf; s13 = kNegInf; }

        // 4. Online Softmax + 0-ULP warp-level P@V skip
        float rm0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
        float rm1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

        const bool skip_pv = __all_sync(0xFFFFFFFFu, (rm0 <= m0 - 25.0f) && (rm1 <= m1 - 25.0f));
        if (!skip_pv) {
            if (rm0 > m0) {
                const float corr0 = (m0 <= -1e29f) ? 0.0f : __expf(m0 - rm0);
                m0 = rm0;
                l0 *= corr0;
                const half2 hc0 = __float2half2_rn(corr0);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    half2 h = __hmul2(*reinterpret_cast<const half2*>(&o0[j]), hc0);
                    o0[j] = *reinterpret_cast<const uint32_t*>(&h);
                }
            }
            const float p00 = (s00 <= -1e29f) ? 0.0f : __expf(s00 - m0);
            const float p01 = (s01 <= -1e29f) ? 0.0f : __expf(s01 - m0);
            const float p10 = (s10 <= -1e29f) ? 0.0f : __expf(s10 - m0);
            const float p11 = (s11 <= -1e29f) ? 0.0f : __expf(s11 - m0);
            float rs0 = (p00 + p01) + (p10 + p11);
            rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 1);
            rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 2);
            l0 += rs0;

            if (rm1 > m1) {
                const float corr1 = (m1 <= -1e29f) ? 0.0f : __expf(m1 - rm1);
                m1 = rm1;
                l1 *= corr1;
                const half2 hc1 = __float2half2_rn(corr1);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    half2 h = __hmul2(*reinterpret_cast<const half2*>(&o1[j]), hc1);
                    o1[j] = *reinterpret_cast<const uint32_t*>(&h);
                }
            }
            const float p02 = (s02 <= -1e29f) ? 0.0f : __expf(s02 - m1);
            const float p03 = (s03 <= -1e29f) ? 0.0f : __expf(s03 - m1);
            const float p12 = (s12 <= -1e29f) ? 0.0f : __expf(s12 - m1);
            const float p13 = (s13 <= -1e29f) ? 0.0f : __expf(s13 - m1);
            float rs1 = (p02 + p03) + (p12 + p13);
            rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 1);
            rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 2);
            l1 += rs1;

            const half2 hp00 = __floats2half2_rn(p00, p01);
            const half2 hp10 = __floats2half2_rn(p10, p11);
            const half2 hp02 = __floats2half2_rn(p02, p03);
            const half2 hp12 = __floats2half2_rn(p12, p13);
            const uint32_t pa0_0 = *reinterpret_cast<const uint32_t*>(&hp00);
            const uint32_t pa0_1 = *reinterpret_cast<const uint32_t*>(&hp10);
            const uint32_t pa1_0 = *reinterpret_cast<const uint32_t*>(&hp02);
            const uint32_t pa1_1 = *reinterpret_cast<const uint32_t*>(&hp12);

            // 5. P @ V [16x128] via full-rate 107.6 TF HMMA.1688.F16 + 8 ldmatrix.x4.trans!
#pragma unroll
            for (int j4 = 0; j4 < 4; ++j4) {
                const int v_col = vc0 + j4 * 32;
                const int jb = j4 * 4;
                uint32_t va0, va1, va2, va3, vb0, vb1, vb2, vb3;
                uint32_t p0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.kv.v[vr0][v_col]));
                uint32_t p1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.kv.v[8 + vr0][v_col]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(va0), "=r"(va1), "=r"(va2), "=r"(va3) : "r"(p0));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(p1));
                hmma_16x8x16_f16(o0[jb+0], o1[jb+0], pa0_0, pa1_0, pa0_1, pa1_1, va0, vb0);
                hmma_16x8x16_f16(o0[jb+1], o1[jb+1], pa0_0, pa1_0, pa0_1, pa1_1, va1, vb1);
                hmma_16x8x16_f16(o0[jb+2], o1[jb+2], pa0_0, pa1_0, pa0_1, pa1_1, va2, vb2);
                hmma_16x8x16_f16(o0[jb+3], o1[jb+3], pa0_0, pa1_0, pa0_1, pa1_1, va3, vb3);
            }
        }
        __syncthreads();
    }

    float* pr0 = part + (((size_t)chunk * nh + h0) * 8 + grp) * 132;
    float* pr1 = part + (((size_t)chunk * nh + h1) * 8 + grp) * 132;
    if (pair == 0) {
        pr0[0] = m0; pr0[1] = l0;
        pr1[0] = m1; pr1[1] = l1;
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        *reinterpret_cast<float2*>(pr0 + 4 + j * 8 + pair * 2) = __half22float2(*reinterpret_cast<const half2*>(&o0[j]));
        *reinterpret_cast<float2*>(pr1 + 4 + j * 8 + pair * 2) = __half22float2(*reinterpret_cast<const half2*>(&o1[j]));
    }
}

// Merge 32 attention chunks in parallel with active-chunk ballot skip!
__global__ void __launch_bounds__(64) k_df2_attn_merge_quant(
    const float* __restrict__ part,
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    int nh)
{
    const int r    = blockIdx.x;    // 0..7
    const int warp = threadIdx.x >> 5; // 0..1
    const int h    = blockIdx.y * 2 + warp; // 0..15
    const int lane = threadIdx.x & 31;      // 0..31 -> 1-to-1 with 32 chunks!
    const int N    = nh * 128;
    if (h >= nh) return;

    __shared__ float sm_w[2][32];
    const float* pc_me = part + (((size_t)lane * nh + h) * 8 + r) * 132;
    const float mc = __ldg(pc_me + 0);
    const float lc = __ldg(pc_me + 1);
    float mmax = mc;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) mmax = fmaxf(mmax, __shfl_xor_sync(0xFFFFFFFFu, mmax, off));
    const float wc = (mc <= -1e29f) ? 0.0f : __expf(mc - mmax);
    const float ltot = df2_warp_sum(lc * wc);
    const float inv_l = (ltot > 0.0f) ? (1.0f / ltot) : 0.0f;
    const float my_w = wc * inv_l;
    sm_w[warp][lane] = my_w;
    const uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, my_w > 0.0f);
    __syncwarp();

#pragma unroll
    for (int jb = 0; jb < 4; ++jb) {
        const int d = jb * 32 + lane;
        float acc = 0.0f;
        for (uint32_t m = active_mask; m != 0u; m &= (m - 1u)) {
            const int c = __ffs((int)m) - 1;
            const float w = sm_w[warp][c];
            const float* pc = part + (((size_t)c * nh + h) * 8 + r) * 132;
            acc = fmaf(w, __ldg(pc + 4 + d), acc);
        }
        df2_warp_quantize_32(acc, r, h * 4 + jb, N, 8, q_dp, q_tc, ds, true);
    }
}

// ============================================================================
// 6. SwiGLU + Quantize (fused d_gu [8, 2*I] -> qa_i [8, I])
// ============================================================================
__global__ void __launch_bounds__(256) k_df2_swiglu_quant(
    const float* __restrict__ gu,
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    int I, int T)
{
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int b = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (blk * 32 >= I) return;
    const int c = blk * 32 + lane;
    const float* row = gu + (size_t)b * (2 * I);
    const float g = row[c];
    const float u = row[I + c];
    const float v = (g / (1.0f + __expf(-g))) * u;
    df2_warp_quantize_32(v, b, blk, I, T, q_dp, q_tc, ds, true);
}

// ============================================================================
// 7. Exact Top-16 over 248,320 Logits + Sequential Q4_0/BF16 Selector Walk
// ============================================================================
__device__ __forceinline__ bool df2_better(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

__device__ __forceinline__ void df2_warp_argmax2(float& bv, int& bi) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (df2_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
}

__device__ __forceinline__ void df2_warp_argmax3(float& bv, int& bi, int& bp) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        int op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
        if (df2_better(ov, oi, bv, bi)) { bv = ov; bi = oi; bp = op; }
    }
}

__global__ void __launch_bounds__(256) k_df2_topk_part(
    const float* __restrict__ logits, int vocab,
    float* __restrict__ cval, int32_t* __restrict__ cidx)
{
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int sm_win;
    const int row = blockIdx.x;
    const int blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int cs = (vocab + kDf2TopBlocks - 1) / kDf2TopBlocks; // <= 1940 (<= 8 elems/thread!)
    const int c0 = blk * cs;
    const int c1 = min(c0 + cs, vocab);

    float rval[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        int i = tid + e * 256;
        rval[e] = (i < cs && c0 + i < c1) ? __ldg(logits + (size_t)row * vocab + c0 + i) : kNegInf;
    }

    for (int k = 0; k < 16; ++k) {
        float bv = kNegInf;
        int bi = 0x7fffffff;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            int i = tid + e * 256;
            if (i < cs && df2_better(rval[e], i, bv, bi)) { bv = rval[e]; bi = i; }
        }
        df2_warp_argmax2(bv, bi);
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0]; int ix = wi[0];
            for (int w = 1; w < 8; ++w) {
                if (df2_better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; }
            }
            const size_t o = ((size_t)row * kDf2TopBlocks + blk) * 16 + k;
            cval[o] = v;
            cidx[o] = (v <= -1e29f) ? -1 : (c0 + ix);
            sm_win = (v > -1e29f) ? ix : -1;
        }
        __syncthreads();
        const int win = sm_win;
        if (win >= 0 && (win & 255) == tid) {
            const int we = win >> 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) if (e == we) rval[e] = kNegInf;
        }
    }
}

template <int MAX_NBLK = kDf2TopBlocks>
__global__ void __launch_bounds__(256, 2) k_df2_topk_merge(
    const float* __restrict__ cval, const int32_t* __restrict__ cidx,
    float* __restrict__ val, int32_t* __restrict__ tok,
    int en_cnt, int cjk_start, int cjk_cnt, int spec_start, int nblk = MAX_NBLK)
{
    constexpr int MAX_NC = MAX_NBLK * 16;
    constexpr int EPT    = (MAX_NC + 255) / 256;
    const int nc = nblk * 16;
    __shared__ float wv[8];
    __shared__ int wi[8], wp[8];
    __shared__ int sm_win_p;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    float sv[EPT];
    int   si[EPT];
#pragma unroll
    for (int e = 0; e < EPT; ++e) {
        int i = tid + e * 256;
        if (i < nc) {
            sv[e] = cval[(size_t)row * nc + i];
            si[e] = cidx[(size_t)row * nc + i];
        } else {
            sv[e] = kNegInf;
            si[e] = -1;
        }
    }

    for (int k = 0; k < 16; ++k) {
        float bv = kNegInf;
        int bi = 0x7fffffff, bp = -1;
#pragma unroll
        for (int e = 0; e < EPT; ++e) {
            if (si[e] >= 0 && df2_better(sv[e], si[e], bv, bi)) { bv = sv[e]; bi = si[e]; bp = tid + e * 256; }
        }
        df2_warp_argmax3(bv, bi, bp);
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; wp[tid >> 5] = bp; }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0]; int ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w) {
                if (df2_better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
            }
            int mapped = (p >= 0) ? ix : 0;
            if (en_cnt > 0) {
                if (mapped >= en_cnt + cjk_cnt) {
                    mapped = spec_start + (mapped - (en_cnt + cjk_cnt));
                } else if (cjk_cnt > 0 && mapped >= en_cnt) {
                    mapped = cjk_start + (mapped - en_cnt);
                }
            }
            val[row * 16 + k] = v;
            tok[row * 16 + k] = mapped;
            sm_win_p = p;
        }
        __syncthreads();
        const int wp_i = sm_win_p;
        if (wp_i >= 0 && (wp_i & 255) == tid) {
            const int we = wp_i >> 8;
#pragma unroll
            for (int e = 0; e < EPT; ++e) if (e == we) si[e] = -1;
        }
    }
}

__device__ __forceinline__ float df2_q4row_at(const uint8_t* __restrict__ row, int i) {
    const uint8_t* blk = row + (size_t)(i >> 5) * 18;
    const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
    const int j = i & 31;
    const int byte = (int)__ldg(blk + 2 + (j & 15));
    return (float)((j < 16 ? (byte & 15) : (byte >> 4)) - 8) * d;
}

__device__ __forceinline__ float df2_q4row_dot8(const uint8_t* __restrict__ row, int lane, const float* __restrict__ vp) {
    const int blk_idx = lane >> 2;
    const int sub4    = lane & 3;
    const uint8_t* blk = row + (size_t)blk_idx * 18;
    const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
    const int off = (sub4 & 1) ? 8 : 0;
    const bool is_hi = (sub4 >= 2);
    const float* v = vp + lane * 8;
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint16_t u16 = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + off + k * 2));
        const int b0 = (int)(u16 & 0xFFu);
        const int b1 = (int)(u16 >> 8);
        const int q0 = (is_hi ? (b0 >> 4) : (b0 & 15)) - 8;
        const int q1 = (is_hi ? (b1 >> 4) : (b1 & 15)) - 8;
        dot = fmaf((float)q0, v[k * 2 + 0], dot);
        dot = fmaf((float)q1, v[k * 2 + 1], dot);
    }
    return dot * d;
}

template <bool Q4>
__global__ void __launch_bounds__(256, 1) k_df2_select(
    const float* __restrict__ hp, int sk_hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
    const uint8_t* __restrict__ pred_cb, const uint8_t* __restrict__ succ_cb,
    int rank, int rows, const int32_t* __restrict__ anchor_tok,
    int32_t* __restrict__ out_tok, float* __restrict__ out_prob,
    float* __restrict__ out_sel_sc = nullptr, float* __restrict__ hp_cache = nullptr)
{
    __shared__ float vp[256];
    __shared__ float sc[16];
    __shared__ int prev;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) prev = *anchor_tok;
    __syncthreads();

    const size_t row_bytes_q4 = (size_t)(rank / 32) * 18;
    const size_t hp_slice = (size_t)rows * rank;
    auto eval_step = [&](int i, int ptok) {
        const size_t hpoff = (size_t)i * rank + tid;
        float hpv = __ldg(hp + hpoff);
        for (int sk = 1; sk < sk_hp; ++sk) hpv += __ldg(hp + (size_t)sk * hp_slice + hpoff);
        if (hp_cache && sk_hp > 1) hp_cache[hpoff] = hpv;
        if constexpr (Q4) {
            vp[tid] = df2_q4row_at(pred_cb + (size_t)ptok * row_bytes_q4, tid) * hpv;
        } else {
            uint16_t h = __ldg(reinterpret_cast<const uint16_t*>(pred_cb) + (size_t)ptok * rank + tid);
            vp[tid] = __uint_as_float((uint32_t)h << 16) * hpv;
        }
        __syncthreads();

        for (int j = w * 2; j < w * 2 + 2; ++j) {
            const int t = __ldg(tok + i * 16 + j);
            float acc = 0.0f;
            if constexpr (Q4) {
                acc = df2_q4row_dot8(succ_cb + (size_t)t * row_bytes_q4, lane, vp);
            } else {
                const uint16_t* row = reinterpret_cast<const uint16_t*>(succ_cb) + (size_t)t * rank + lane * 8;
#pragma unroll
                for (int e = 0; e < 8; ++e) acc = fmaf(__uint_as_float((uint32_t)__ldg(row + e) << 16), vp[lane * 8 + e], acc);
            }
            acc = df2_warp_sum(acc);
            if (lane == 0) sc[j] = __ldg(unary + i * 16 + j) + acc;
        }
        __syncthreads();
    };

    __shared__ int     sm_piv_i[4];
    __shared__ int32_t top_piv_tok[4];
    __shared__ float   top_piv_cond[4];
    __shared__ float   top_piv_joint[4];
    float main_surv = 1.0f;
    if (tid < 4) {
        sm_piv_i[tid] = 0;
        top_piv_tok[tid] = 0;
        top_piv_cond[tid] = 0.0f;
        top_piv_joint[tid] = 0.0f;
    }
    __syncthreads();

    for (int i = 0; i < rows; ++i) {
        eval_step(i, prev);
        if (out_sel_sc && tid < 16) out_sel_sc[i * 16 + tid] = sc[tid];
        if (tid == 0) {
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < 16; ++j) {
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            }
            float z = 0.0f;
            for (int j = 0; j < 16; ++j) z += __expf(sc[j] - bv);
            out_tok[i] = tok[i * 16 + bj];
            out_prob[i] = 1.0f / z;
            prev = out_tok[i];

            // At depth 1 (i == 0), extract 2nd..6th distinct root candidates for zero-VRAM Wide Root-Fanout Tree (T<=16)!
            if (i == 0) {
                __shared__ int sm_used[6];
                sm_used[0] = bj;
                for (int k = 1; k <= 5; ++k) {
                    int bk = -1;
                    float bvk = -1e30f;
                    for (int j = 0; j < 16; ++j) {
                        bool dup = false;
                        for (int u = 0; u < k; ++u) if (j == sm_used[u] || tok[j] == tok[sm_used[u]]) dup = true;
                        if (!dup && sc[j] > bvk) { bvk = sc[j]; bk = j; }
                    }
                    sm_used[k] = (bk >= 0) ? bk : bj;
                    out_tok[7 + (k - 1)]  = (bk >= 0) ? tok[bk] : tok[bj];
                    out_prob[7 + (k - 1)] = (bk >= 0) ? (__expf(bvk - bv) / z) : 0.0f;
                }
            } else {
                // v10 Pillar 2C: Collect Top-4 highest joint-probability mid-chain forks across ALL depths 1..rows-1
                // (evaluates top-2 distinct non-main tokens at each depth -> allows multi-way mid-chain splits!)
                const int32_t mtok = out_tok[i];
                int32_t seen_alt = mtok;
                for (int r = 0; r < 2; ++r) {
                    int sj = -1;
                    float sv = -1e30f;
                    for (int j = 0; j < 16; ++j) {
                        const int32_t tj = tok[i * 16 + j];
                        if (tj != mtok && tj != seen_alt && sc[j] > sv) { sv = sc[j]; sj = j; }
                    }
                    if (sj < 0) break;
                    const int32_t alt_t = tok[i * 16 + sj];
                    seen_alt = alt_t;
                    const float sp = __expf(sv - bv) / z;
                    const float jp = main_surv * sp;
                    if (jp > top_piv_joint[3]) {
                        int pos = 3;
                        while (pos > 0 && jp > top_piv_joint[pos - 1]) {
                            sm_piv_i[pos]      = sm_piv_i[pos - 1];
                            top_piv_tok[pos]   = top_piv_tok[pos - 1];
                            top_piv_cond[pos]  = top_piv_cond[pos - 1];
                            top_piv_joint[pos] = top_piv_joint[pos - 1];
                            --pos;
                        }
                        sm_piv_i[pos]      = i;
                        top_piv_tok[pos]   = alt_t;
                        top_piv_cond[pos]  = sp;
                        top_piv_joint[pos] = jp;
                    }
                }
            }
            main_surv *= out_prob[i];
        }
        __syncthreads();
    }
    if (tid == 0) {
        for (int k = 12; k < 20; ++k) { out_tok[k] = 0; out_prob[k] = 0.0f; }
        for (int p = 0; p < 4; ++p) {
            const int base = 20 + p * 4;
            out_tok[base + 0] = sm_piv_i[p];      out_prob[base + 0] = top_piv_joint[p];
            out_tok[base + 1] = top_piv_tok[p];   out_prob[base + 1] = top_piv_cond[p];
            out_tok[base + 2] = 0;                out_prob[base + 2] = 0.0f;
            out_tok[base + 3] = 0;                out_prob[base + 3] = 0.0f;
        }
    }
}

// Odyssey Canto IV: 8-SM Parallel Continuation Selector (ALL 8 tree branches in parallel, 8 warps/CTA -> 2 items/warp!)
//   block 0: alt0 -> c1 [12], c2 [13], c3 [14] (steps 1, 2, 3)
//   block 1: alt1 -> c1 [15], c2 [16]          (steps 1, 2)
//   block 2: alt2 -> c1 [17], c2 [18]          (steps 1, 2)
//   block 3: alt3 -> c1 [19]                   (step 1)
//   block 4..7: piv[0..3] -> c1 [20+4p+2], c2 [20+4p+3] (p<2)
template <bool Q4>
__global__ void __launch_bounds__(256) k_df2_select_cont(
    const float* __restrict__ hp, int sk_hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
    const uint8_t* __restrict__ pred_cb, const uint8_t* __restrict__ succ_cb,
    int rank, int rows, int32_t* __restrict__ out_tok, float* __restrict__ out_prob)
{
    __shared__ float vp[256];
    __shared__ float sc[16];
    __shared__ int   sm_prev;
    __shared__ int   sm_step0;
    __shared__ int   sm_nsteps;
    __shared__ int   sm_out0;
    const int bid  = blockIdx.x; // 0..7
    const int tid  = threadIdx.x;
    const int w    = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        if (bid == 0)      { sm_prev = out_tok[7];  sm_step0 = 1; sm_nsteps = (rows >= 4) ? 3 : ((rows >= 3) ? 2 : 0); sm_out0 = 12; }
        else if (bid == 1) { sm_prev = out_tok[8];  sm_step0 = 1; sm_nsteps = (rows >= 3) ? 2 : 0; sm_out0 = 15; }
        else if (bid == 2) { sm_prev = out_tok[9];  sm_step0 = 1; sm_nsteps = (rows >= 3) ? 2 : 0; sm_out0 = 17; }
        else if (bid == 3) { sm_prev = out_tok[10]; sm_step0 = 1; sm_nsteps = (rows >= 2) ? 1 : 0; sm_out0 = 19; }
        else {
            const int p = bid - 4;
            const int base = 20 + p * 4;
            const int pi = out_tok[base + 0];
            sm_prev   = out_tok[base + 1];
            sm_step0  = pi + 1;
            sm_nsteps = (pi >= 1) ? ((p < 2) ? 2 : 1) : 0;
            sm_out0   = base + 2;
        }
    }
    __syncthreads();

    const int nsteps = sm_nsteps;
    if (nsteps <= 0) return;

    const size_t row_bytes_q4 = (size_t)(rank / 32) * 18;
    const size_t hp_slice = (size_t)rows * rank;
    const int step0 = sm_step0;
    const int out0  = sm_out0;

#pragma unroll 1
    for (int k = 0; k < nsteps; ++k) {
        const int step_i = step0 + k;
        if (step_i >= rows) break;
        const int ptok = sm_prev;
        const size_t hpoff = (size_t)step_i * rank + tid;
        float hpv = __ldg(hp + hpoff);
        for (int sk = 1; sk < sk_hp; ++sk) hpv += __ldg(hp + (size_t)sk * hp_slice + hpoff);
        if constexpr (Q4) {
            vp[tid] = df2_q4row_at(pred_cb + (size_t)ptok * row_bytes_q4, tid) * hpv;
        } else {
            uint16_t h = __ldg(reinterpret_cast<const uint16_t*>(pred_cb) + (size_t)ptok * rank + tid);
            vp[tid] = __uint_as_float((uint32_t)h << 16) * hpv;
        }
        __syncthreads();

        for (int j = w * 2; j < w * 2 + 2; ++j) {
            const int t = __ldg(tok + step_i * 16 + j);
            float acc = 0.0f;
            if constexpr (Q4) {
                acc = df2_q4row_dot8(succ_cb + (size_t)t * row_bytes_q4, lane, vp);
            } else {
                const uint16_t* row = reinterpret_cast<const uint16_t*>(succ_cb) + (size_t)t * rank + lane * 8;
#pragma unroll
                for (int e = 0; e < 8; ++e) acc = fmaf(__uint_as_float((uint32_t)__ldg(row + e) << 16), vp[lane * 8 + e], acc);
            }
            acc = df2_warp_sum(acc);
            if (lane == 0) sc[j] = __ldg(unary + step_i * 16 + j) + acc;
        }
        __syncthreads();

        if (tid == 0) {
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < 16; ++j) {
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            }
            float z = 0.0f;
            for (int j = 0; j < 16; ++j) z += __expf(sc[j] - bv);
            const int32_t chosen = tok[step_i * 16 + bj];
            out_tok[out0 + k]  = chosen;
            out_prob[out0 + k] = 1.0f / z;
            sm_prev = chosen;
        }
        __syncthreads();
    }
}

} // namespace

// ============================================================================
// Dflash2Sm75 Lifecycle & Init
// ============================================================================
Dflash2Sm75::~Dflash2Sm75() { destroy(); }

void Dflash2Sm75::destroy() {
    for (int i = 0; i <= 16; ++i) {
        if (graphs_[i]) { cudaGraphExecDestroy(graphs_[i]); graphs_[i] = nullptr; }
        if (ctx_graphs_[i]) { cudaGraphExecDestroy(ctx_graphs_[i]); ctx_graphs_[i] = nullptr; }
    }
    captured_taps_ptr_ = nullptr;
    captured_ctx_taps_ptr_ = nullptr;
    h_meta_slot_ = 0;
    h_meta_inflight_ = 0;
    auto cfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cfree(d_weight_slab_);
    cfree(d_draft_lm_slab_);
    cfree(d_f32_slab_);
    cfree(d_cb_slab_);
    cfree(d_scratch_);
    if (h_anchor_emb_)  { cudaFreeHost(h_anchor_emb_);  h_anchor_emb_ = nullptr; }
    if (h_meta_)        { cudaFreeHost(h_meta_);        h_meta_ = nullptr; }
    if (h_out_tok_)     { cudaFreeHost(h_out_tok_);     h_out_tok_ = nullptr; }
    if (h_out_prob_)    { cudaFreeHost(h_out_prob_);    h_out_prob_ = nullptr; }
    if (h_top16_pin_)   { cudaFreeHost(h_top16_pin_);   h_top16_pin_ = nullptr; }
    ready_ = false;
    core_152k_ = false;
    draft_en_cnt_ = 0;
    draft_cjk_start_ = 0;
    draft_cjk_cnt_ = 0;
    draft_vocab_ = 248320;
    captured_taps_ptr_ = nullptr;
}

bool Dflash2Sm75::init(const std::string& pack_path,
                       const Sm75Matrix& target_lm_head,
                       const TokenEmbedRam& embed_ram,
                       cudaStream_t stream,
                       std::string& err,
                       const std::string& trunk_gguf,
                       int draft_head_bits,
                       int draft_vocab_mode)
{
    destroy();
    lm_head_ = &target_lm_head;
    embed_ram_ = &embed_ram;
    s_ = stream;

    auto t0 = std::chrono::steady_clock::now();
    std::FILE* f = std::fopen(pack_path.c_str(), "rb");
    if (!f) { err = "dflash2: failed to open pack: " + pack_path; return false; }

    struct FileClose { std::FILE* fp; ~FileClose() { if (fp) std::fclose(fp); } } fc{f};

    char magic[4] = {};
    uint32_t ver = 0, idx_len = 0;
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "DF2P", 4) != 0 ||
        std::fread(&ver, 4, 1, f) != 1 || std::fread(&idx_len, 4, 1, f) != 1 || ver != 1 || idx_len > (16u << 20)) {
        err = "dflash2: invalid DF2P header";
        return false;
    }

    std::string idx_str(idx_len, '\0');
    if (std::fread(idx_str.data(), 1, idx_len, f) != idx_len) {
        err = "dflash2: truncated index";
        return false;
    }
    const int64_t data_base = 12 + (int64_t)idx_len;

    struct Df2Tensor {
        std::string name, dtype;
        int rows = 0, cols = 0;
        uint64_t off = 0, bytes = 0;
    };
    std::unordered_map<std::string, Df2Tensor> tmap;
    std::istringstream iss(idx_str);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::istringstream ls(line);
        std::string kind;
        ls >> kind;
        if (kind == "end") break;
        if (kind == "cfg") {
            std::string k, v;
            ls >> k >> v;
            if (k == "hidden") N_ = std::stoi(v);
            else if (k == "layers") L_ = std::stoi(v);
            else if (k == "heads") NH_ = std::stoi(v);
            else if (k == "kv_heads") NKV_ = std::stoi(v);
            else if (k == "head_dim") HD_ = std::stoi(v);
            else if (k == "inter") I_ = std::stoi(v);
            else if (k == "window") window_ = std::stoi(v);
            else if (k == "rope_theta") theta_ = std::stof(v);
            else if (k == "eps") eps_ = std::stof(v);
            else if (k == "conv_group") group_ = std::stoi(v);
            else if (k == "mask_token") mask_token_ = std::stoi(v);
            else if (k == "rank") rank_ = std::stoi(v);
            else if (k == "vocab") vocab_ = std::stoi(v);
            else if (k == "taps") {
                int cnt = 1;
                for (char ch : v) if (ch == ',') ++cnt;
                n_taps_ = cnt;
            }
        } else if (kind == "t") {
            Df2Tensor t;
            ls >> t.name >> t.dtype >> t.rows >> t.cols >> t.off >> t.bytes;
            tmap[t.name] = t;
        }
    }

    if (N_ != 2048 || L_ != 5 || NH_ != 16 || NKV_ != 2 || HD_ != 128 || I_ != 6144 || rank_ != 256 || n_taps_ != 5) {
        err = "dflash2: unexpected Qwen4 DFlash2 geometry";
        return false;
    }

    auto read_raw = [&](const std::string& name, std::vector<uint8_t>& out, uint32_t& gtype, int& M, int& K) -> bool {
        auto it = tmap.find(name);
        if (it == tmap.end()) { err = "dflash2: missing tensor " + name; return false; }
        const Df2Tensor& t = it->second;
        if (t.dtype == "q4_0") gtype = GGML_Q4_0;
        else if (t.dtype == "q8_0") gtype = GGML_Q8_0;
        else if (t.dtype == "f32") gtype = GGML_F32;
        else gtype = 999;
        M = t.rows; K = t.cols;
        out.resize((size_t)t.bytes);
#if defined(_WIN32)
        _fseeki64(f, data_base + (long long)t.off, SEEK_SET);
#else
        fseeko(f, data_base + (off_t)t.off, SEEK_SET);
#endif
        if (std::fread(out.data(), 1, out.size(), f) != out.size()) {
            err = "dflash2: read failed for " + name;
            return false;
        }
        return true;
    };

    struct PendingMat { Sm75Matrix* dst; RepackedMatrixHost host; size_t off; };
    struct PendingRaw { void** dst; std::vector<uint8_t> data; size_t off; };
    std::vector<PendingMat> pmats;
    std::vector<PendingRaw> pf32s;
    std::vector<PendingRaw> pcbs;

    auto add_mat = [&](const std::string& name, Sm75Matrix* dst) -> bool {
        std::vector<uint8_t> raw; uint32_t ty; int M, K;
        if (!read_raw(name, raw, ty, M, K)) return false;
        RepackedMatrixHost h;
        repack_ggml_to_sm75(ty, raw.data(), M, K, h, false, false);
        pmats.push_back({dst, std::move(h), 0});
        return true;
    };

    auto add_concat = [&](const std::vector<std::string>& names, Sm75Matrix* dst) -> bool {
        std::vector<std::vector<uint8_t>> raws(names.size());
        std::vector<const uint8_t*> ptrs(names.size());
        std::vector<int> Ms(names.size());
        uint32_t ty0 = 0; int K0 = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            uint32_t ty; int M, K;
            if (!read_raw(names[i], raws[i], ty, M, K)) return false;
            if (i == 0) { ty0 = ty; K0 = K; }
            else if (ty != ty0 || K != K0) { err = "dflash2: concat mismatch on " + names[i]; return false; }
            ptrs[i] = raws[i].data();
            Ms[i] = M;
        }
        RepackedMatrixHost h;
        repack_ggml_concat_to_sm75(ty0, ptrs, Ms, K0, h, false);
        pmats.push_back({dst, std::move(h), 0});
        return true;
    };

    auto add_f32 = [&](const std::string& name, float** dst) -> bool {
        std::vector<uint8_t> raw; uint32_t ty; int M, K;
        if (!read_raw(name, raw, ty, M, K)) return false;
        pf32s.push_back({reinterpret_cast<void**>(dst), std::move(raw), 0});
        return true;
    };

    if (!add_mat("fc.weight", &fc_w_)) return false;
    if (!add_mat("candidate_selector.hidden_projection.weight", &sel_proj_w_)) return false;
    if (!add_f32("hidden_norm.weight", &d_hidden_norm_)) return false;
    if (!add_f32("norm.weight", &d_final_norm_)) return false;

    std::vector<std::string> all_kv_names;
    all_kv_names.reserve((size_t)L_ * 2);
    for (int l = 0; l < L_; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        LayerW& lw = layers_[l];
        if (!add_mat(p + "attention_conv.kernel_projection.weight", &lw.akp)) return false;
        if (!add_concat({p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"}, &lw.qkv)) return false;
        all_kv_names.push_back(p + "self_attn.k_proj.weight");
        all_kv_names.push_back(p + "self_attn.v_proj.weight");
        if (!add_mat(p + "self_attn.o_proj.weight", &lw.o_proj)) return false;
        if (!add_mat(p + "mlp_conv.kernel_projection.weight", &lw.mkp)) return false;
        if (!add_concat({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, &lw.gu)) return false;
        if (!add_mat(p + "mlp.down_proj.weight", &lw.down)) return false;

        if (!add_f32(p + "attention_conv.base_kernel", &lw.d_base_a)) return false;
        if (!add_f32(p + "mlp_conv.base_kernel", &lw.d_base_m)) return false;
        if (!add_f32(p + "input_layernorm.weight", &lw.d_in_ln)) return false;
        if (!add_f32(p + "post_attention_layernorm.weight", &lw.d_post_ln)) return false;
        if (!add_f32(p + "self_attn.q_norm.weight", &lw.d_q_norm)) return false;
        if (!add_f32(p + "self_attn.k_norm.weight", &lw.d_k_norm)) return false;
    }
    if (!add_concat(all_kv_names, &all_kv_w_)) return false;

    // Selector codebooks (kept in raw row order for fast gather!)
    {
        auto it_p = tmap.find("candidate_selector.predecessor_codebook");
        auto it_s = tmap.find("candidate_selector.successor_codebook");
        if (it_p == tmap.end() || it_s == tmap.end()) { err = "dflash2: missing selector codebooks"; return false; }
        cb_is_q4_ = (it_p->second.dtype == "q4_0");
        std::vector<uint8_t> raw_p, raw_s; uint32_t ty; int M, K;
        if (!read_raw(it_p->second.name, raw_p, ty, M, K)) return false;
        if (!read_raw(it_s->second.name, raw_s, ty, M, K)) return false;
        pcbs.push_back({reinterpret_cast<void**>(&d_pred_cb_), std::move(raw_p), 0});
        pcbs.push_back({reinterpret_cast<void**>(&d_succ_cb_), std::move(raw_s), 0});
    }

    // Upload 3 weight slabs
    size_t w_bytes = 0; for (auto& m : pmats) { m.off = w_bytes; w_bytes = df2_align256(w_bytes + m.host.blob.size()); }
    size_t f_bytes = 0; for (auto& v : pf32s) { v.off = f_bytes; f_bytes = df2_align256(f_bytes + v.data.size()); }
    size_t c_bytes = 0; for (auto& v : pcbs)  { v.off = c_bytes; c_bytes = df2_align256(c_bytes + v.data.size()); }

    DF2_CK(cudaMalloc(&d_weight_slab_, w_bytes), "malloc weight_slab");
    DF2_CK(cudaMalloc(&d_f32_slab_,    f_bytes), "malloc f32_slab");
    DF2_CK(cudaMalloc(&d_cb_slab_,     c_bytes), "malloc cb_slab");

    for (auto& m : pmats) {
        DF2_CK(cudaMemcpy(d_weight_slab_ + m.off, m.host.blob.data(), m.host.blob.size(), cudaMemcpyHostToDevice), "H2D mat");
        *m.dst = bind_sm75_matrix(m.host, d_weight_slab_ + m.off);
        m.host.blob.clear(); m.host.blob.shrink_to_fit();
    }
    for (auto& v : pf32s) {
        DF2_CK(cudaMemcpy(d_f32_slab_ + v.off, v.data.data(), v.data.size(), cudaMemcpyHostToDevice), "H2D f32");
        *v.dst = d_f32_slab_ + v.off;
    }
    for (auto& v : pcbs) {
        DF2_CK(cudaMemcpy(d_cb_slab_ + v.off, v.data.data(), v.data.size(), cudaMemcpyHostToDevice), "H2D cb");
        *v.dst = d_cb_slab_ + v.off;
    }

    // v10 Pillar 2A: Fast Multilingual Draft-Only LM Head (Core-152k / Core-96k / Core-64k in IQ2_S / Q2_K / IQ3_S / Q4_K!)
    draft_vocab_ = vocab_;
    draft_en_cnt_ = 0;
    draft_cjk_start_ = 0;
    draft_cjk_cnt_ = 0;
    core_152k_ = false;
    size_t dlm_bytes = 0;
    if (draft_head_bits < 6 && draft_vocab_mode != 248 && !trunk_gguf.empty() && vocab_ == 248320) {
        GgufFile gf;
        std::string gerr;
        if (gf.open(trunk_gguf, gerr)) {
            const GgufTensor* t_lm = gf.find_tensor("output.weight");
            if (t_lm && t_lm->n_dims >= 2 && (int)t_lm->dims[0] == N_ && (int)t_lm->dims[1] == vocab_) {
                std::vector<uint8_t> raw_lm((size_t)t_lm->nbytes());
                if (gf.read_tensor(*t_lm, raw_lm.data())) {
                    size_t rb = raw_lm.size() / (size_t)vocab_;
                    std::vector<const uint8_t*> srcs;
                    std::vector<int> ms;
                    if (draft_vocab_mode == 64) {
                        draft_en_cnt_    = 45056;
                        draft_cjk_start_ = 95744;
                        draft_cjk_cnt_   = 20416;
                        srcs = {raw_lm.data(), raw_lm.data() + (size_t)draft_cjk_start_ * rb, raw_lm.data() + (size_t)kCoreSpecStart * rb};
                        ms   = {draft_en_cnt_, draft_cjk_cnt_, kCoreSpecCount};
                    } else if (draft_vocab_mode == 96) {
                        draft_en_cnt_    = 65536;
                        draft_cjk_start_ = 95744;
                        draft_cjk_cnt_   = 30656;
                        srcs = {raw_lm.data(), raw_lm.data() + (size_t)draft_cjk_start_ * rb, raw_lm.data() + (size_t)kCoreSpecStart * rb};
                        ms   = {draft_en_cnt_, draft_cjk_cnt_, kCoreSpecCount};
                    } else {
                        draft_en_cnt_    = kCoreVocabBase;
                        draft_cjk_start_ = 0;
                        draft_cjk_cnt_   = 0;
                        srcs = {raw_lm.data(), raw_lm.data() + (size_t)kCoreSpecStart * rb};
                        ms   = {kCoreVocabBase, kCoreSpecCount};
                    }
                    RepackedMatrixHost h_dlm;
                    if (draft_head_bits == 1) {
                        repack_ggml_slices_iq2s_mt(t_lm->type, srcs, ms, N_, h_dlm, 16);
                    } else if (draft_head_bits == 2) {
                        repack_ggml_slices_q2k_mt(t_lm->type, srcs, ms, N_, h_dlm, 16);
                    } else if (draft_head_bits == 3) {
                        repack_ggml_slices_iq3s_mt(t_lm->type, srcs, ms, N_, h_dlm, 16);
                    } else {
                        repack_ggml_slices_q4k_mt(t_lm->type, srcs, ms, N_, h_dlm, 16);
                    }
                    dlm_bytes = h_dlm.blob.size();
                    DF2_CK(cudaMalloc(&d_draft_lm_slab_, dlm_bytes), "malloc draft_lm_slab");
                    DF2_CK(cudaMemcpy(d_draft_lm_slab_, h_dlm.blob.data(), dlm_bytes, cudaMemcpyHostToDevice), "H2D draft_lm");
                    draft_lm_head_ = bind_sm75_matrix(h_dlm, d_draft_lm_slab_);
                    lm_head_ = &draft_lm_head_;
                    draft_vocab_ = draft_en_cnt_ + draft_cjk_cnt_ + kCoreSpecCount;
                    core_152k_ = true;
                }
            }
        }
    }

    // Allocate unified scratch + FP16 KV ring slab
    auto layout_scratch = [&](Df2AllocCursor& c) {
        for (int l = 0; l < L_; ++l) {
            d_kring_[l] = c.take<half>((size_t)NKV_ * kRing * HD_);
            d_vring_[l] = c.take<half>((size_t)NKV_ * kRing * HD_);
        }
        d_ring_tag_    = c.take<int64_t>(kRing);
        d_mask_emb_    = c.take<float>(N_);
        d_anchor_emb_  = c.take<float>(N_);
        d_rope_inv_    = c.take<double>(64);

        d_fcy_      = c.take<float>(16 * N_);
        d_hctx_     = c.take<float>(16 * N_);
        d_ctx_kv_   = c.take<float>(16 * L_ * 2 * NKV_ * HD_);
        d_h_        = c.take<float>(kRows * N_);
        d_xn_       = c.take<float>(kRows * N_);
        d_dyn_      = c.take<float>(kRows * 512);
        d_qkv_      = c.take<float>(kRows * (NH_ + 2 * NKV_) * HD_);
        d_qn_       = c.take<half>(kRows * NH_ * HD_);
        d_kblk_     = c.take<half>(kRows * NKV_ * HD_);
        d_vblk_     = c.take<half>(kRows * NKV_ * HD_);
        d_ao_       = c.take<float>(kRows * N_);
        d_o_        = c.take<float>(kRows * N_);
        d_ss_part_  = c.take<float>(kRows * (N_ >> 4));
        d_gu_       = c.take<float>(kRows * 2 * I_);
        d_mlp_      = c.take<float>(kRows * N_);
        d_fn_       = c.take<float>(kRows * N_);
        d_hsel_     = c.take<float>(kDrafts * rank_);
        d_logits_   = nullptr; // fused away by df2_lm_topk16_sm75 (saves 4.3 MiB VRAM!)
        d_part_     = c.take<float>((size_t)kDf2AttnChunks * NH_ * kRows * 132);
        {
            int sm_c = 68;
            cudaDeviceGetAttribute(&sm_c, cudaDevAttrMultiProcessorCount, 0);
            g_df2_top_blocks = std::clamp(sm_c * 4, 112, kDf2TopBlocksMax);
        }
        d_top_cval_ = c.take<float>((size_t)kDrafts * g_df2_top_blocks * kTopK);
        d_top_cidx_ = c.take<int32_t>((size_t)kDrafts * g_df2_top_blocks * kTopK);
        d_top_val_  = c.take<float>((size_t)kDrafts * kTopK);
        d_top_tok_  = c.take<int32_t>((size_t)kDrafts * kTopK);
        d_sel_sc_   = c.take<float>((size_t)kDrafts * kTopK);
        d_split_    = c.take<float>((size_t)16 * 16 * 8192);
        d_split_dyn_= c.take<float>((size_t)16 * kRows * 512);
        d_meta_     = c.take<int32_t>(16);
        d_out_tok_  = c.take<int32_t>(kOutMax);
        d_out_prob_ = c.take<float>(kOutMax);

        auto alloc_qa = [&](QuantAct& qa, int maxT, int maxK) {
            qa.max_T = maxT; qa.max_K = maxK;
            qa.q_dp = c.take<int8_t>((size_t)maxT * maxK);
            qa.q_tc = c.take<int32_t>((size_t)((maxT + 7) / 8) * (maxK / 16) * 32);
            qa.ds   = c.take<float2>((size_t)maxT * (maxK / 32));
        };
        alloc_qa(qa_tap_, 16, n_taps_ * N_);
        alloc_qa(qa_ctx_, 16, N_);
        alloc_qa(qa_blk_, 8,  N_);
        alloc_qa(qa_i_,   8,  I_);
    };
    Df2AllocCursor c1;
    layout_scratch(c1);
    DF2_CK(cudaMalloc(&d_scratch_, c1.pos), "malloc scratch");
    Df2AllocCursor c2{0, d_scratch_};
    layout_scratch(c2);

    // Pinned host staging
    DF2_CK(cudaHostAlloc(&h_anchor_emb_,  (size_t)N_ * 4, cudaHostAllocDefault), "h_anchor_emb");
    DF2_CK(cudaHostAlloc(&h_meta_,        256 * 4 * 4,    cudaHostAllocDefault), "h_meta");
    DF2_CK(cudaHostAlloc(&h_out_tok_,    kOutMax * 4,    cudaHostAllocDefault), "h_out_tok");
    DF2_CK(cudaHostAlloc(&h_out_prob_,   kOutMax * 4,    cudaHostAllocDefault), "h_out_prob");
    DF2_CK(cudaHostAlloc(&h_top16_pin_,  sizeof(Df2Top16), cudaHostAllocDefault), "h_top16_pin");

    // Precompute & upload mask_emb and rope_inv table once!
    std::vector<float> h_mask(N_);
    int32_t mt = mask_token_;
    embed_ram_->gather(&mt, 1, h_mask.data());
    DF2_CK(cudaMemcpy(d_mask_emb_, h_mask.data(), (size_t)N_ * 4, cudaMemcpyHostToDevice), "H2D mask_emb");

    double h_inv[64];
    for (int i = 0; i < 64; ++i) h_inv[i] = std::pow((double)theta_, -(double)(2 * i) / 128.0);
    DF2_CK(cudaMemcpy(d_rope_inv_, h_inv, sizeof(h_inv), cudaMemcpyHostToDevice), "H2D rope_inv");

    DF2_CK(cudaMemset(d_ring_tag_, 0xff, (size_t)kRing * 8), "memset ring_tag");
    for (int l = 0; l < L_; ++l) {
        DF2_CK(cudaMemset(d_kring_[l], 0, (size_t)NKV_ * kRing * HD_ * sizeof(half)), "memset kring");
        DF2_CK(cudaMemset(d_vring_[l], 0, (size_t)NKV_ * kRing * HD_ * sizeof(half)), "memset vring");
    }

    epoch_ = 1;
    ready_ = true;

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    size_t tot_mb = (w_bytes + f_bytes + c_bytes + dlm_bytes + c1.pos) >> 20;
    char dlm_tag[64];
    if (!core_152k_) {
        std::snprintf(dlm_tag, sizeof(dlm_tag), "Shared248k-Q6K");
    } else {
        const char* fstr = (draft_lm_head_.fmt == Sm75Format::IQ2S) ? "IQ2S"
                         : (draft_lm_head_.fmt == Sm75Format::Q2K  ? "Q2K"
                         : (draft_lm_head_.fmt == Sm75Format::IQ3S ? "IQ3S" : "Q4K"));
        std::snprintf(dlm_tag, sizeof(dlm_tag), "Core%dk-%s", (draft_vocab_ + 500) / 1000, fstr);
    }
    std::fprintf(stderr, "[dflash2-sm75] Loaded & repacked in %.2f s | VRAM=%zu MiB (W=%.1f + DraftLM=%.1f [%s] + CB=%.1f + scr=%.1f MiB, FP16 KV)\n",
                 dt, tot_mb, (w_bytes + f_bytes) / 1048576.0, dlm_bytes / 1048576.0,
                 dlm_tag, c_bytes / 1048576.0, c1.pos / 1048576.0);
    return true;
}

void Dflash2Sm75::reset() {
    if (!ready_) return;
    ++epoch_;
    if (epoch_ > 1000000) {
        epoch_ = 1;
        cudaMemsetAsync(d_ring_tag_, 0xff, (size_t)kRing * 8, s_);
        cudaStreamSynchronize(s_);
    }
}

bool Dflash2Sm75::record_context_ops(const float* d_taps_packed, int n_ctx, cudaStream_t st) {
    if (n_ctx <= 0) return true;
    const int tap_w = n_taps_ * N_;
    quantize_act_sm75(d_taps_packed, n_ctx, tap_w, qa_tap_, st);
    int sk_fc = sm75_matmul_splitk(fc_w_, qa_tap_, nullptr, d_fcy_, n_ctx, d_split_, st);
    k_df2_rms_quant<<<n_ctx, 256, 0, st>>>(
        (sk_fc > 1) ? d_split_ : d_fcy_, d_hidden_norm_, nullptr,
        (n_ctx >= 4) ? nullptr : qa_ctx_.q_dp, qa_ctx_.q_tc, qa_ctx_.ds,
        n_ctx, N_, eps_, (n_ctx >= 4), sk_fc);

    int sk_kv = 1;
    if (n_ctx == 8 && all_kv_w_.fmt == Sm75Format::Q4_0) {
        df2_mat_q4_0_t8(all_kv_w_, qa_ctx_, d_ctx_kv_, st);
    } else {
        sk_kv = sm75_matmul_splitk(all_kv_w_, qa_ctx_, nullptr, d_ctx_kv_, n_ctx, d_split_, st);
    }
    Df2KvPtrs kvp;
    for (int l = 0; l < L_; ++l) {
        kvp.gk[l] = layers_[l].d_k_norm;
        kvp.kr[l] = d_kring_[l];
        kvp.vr[l] = d_vring_[l];
    }
    k_df2_kv_ring_all5<<<dim3(n_ctx, NKV_, L_), 128, 0, st>>>(
        (sk_kv > 1) ? d_split_ : d_ctx_kv_, n_ctx, sk_kv, kvp, d_meta_, d_rope_inv_,
        d_ring_tag_, kRing, NKV_, L_, eps_);
    return true;
}

bool Dflash2Sm75::record_block_ops(cudaStream_t st) {
    // Build [anchor_emb, 7 x mask_emb] -> d_h, apply layer 0 input_layernorm -> d_xn & qa_blk
    k_df2_init_block_rms_quant<<<kRows, 256, 0, st>>>(
        d_anchor_emb_, d_mask_emb_, layers_[0].d_in_ln, d_h_, d_xn_,
        nullptr, qa_blk_.q_tc, qa_blk_.ds, N_, eps_);

    auto mat_dyn_t8 = [&](const Sm75Matrix& W, const QuantAct& act, float* d_y, float* d_spl) -> int {
        if (W.fmt == Sm75Format::Q4_0) {
            df2_mat_q4_0_t8_sk2(W, act, d_spl, st);
            return 2;
        }
        return sm75_matmul_splitk(W, act, nullptr, d_y, kRows, d_spl, st);
    };

    for (int l = 0; l < L_; ++l) {
        const LayerW& lw = layers_[l];
        int sk_akp = mat_dyn_t8(lw.akp, qa_blk_, d_dyn_, d_split_dyn_);
        const float* dyn_a = (sk_akp > 1) ? d_split_dyn_ : d_dyn_;
        k_df2_conv_quant<<<dim3((N_ >> 5) / 8, kRows), 256, 0, st>>>(
            d_xn_, dyn_a, 512, sk_akp, lw.d_base_a, N_, group_,
            nullptr, qa_blk_.q_tc, qa_blk_.ds, kRows);
        if (lw.qkv.fmt == Sm75Format::Q4_0) df2_mat_q4_0_t8(lw.qkv, qa_blk_, d_qkv_, st);
        else sm75_matmul(lw.qkv, qa_blk_, nullptr, d_qkv_, kRows, d_split_, st);

        k_df2_norm_rope_qkv_blk<<<dim3(kRows, NH_ + NKV_), 128, 0, st>>>(
            d_qkv_, lw.d_q_norm, lw.d_k_norm, d_meta_, d_rope_inv_,
            d_qn_, d_kblk_, d_vblk_, NH_, NKV_, eps_);
        k_df2_attn_split<<<dim3(NKV_, kDf2AttnChunks), 128, 0, st>>>(
            d_qn_, d_kring_[l], d_vring_[l], d_kblk_, d_vblk_,
            d_ring_tag_, d_meta_, d_part_, kRing, window_, NH_, NKV_);
        k_df2_attn_merge_quant<<<dim3(kRows, NH_ / 2), 64, 0, st>>>(
            d_part_, nullptr, qa_blk_.q_tc, qa_blk_.ds, NH_);
        if (lw.o_proj.fmt == Sm75Format::Q4_0) {
            df2_mat_conv_res_q4_0_t8(lw.o_proj, qa_blk_, dyn_a, 256, 512, sk_akp,
                                     lw.d_base_a + 2 * N_, d_h_, d_ss_part_, group_, st);
            k_df2_rms_quant_hiocc<<<dim3(N_ / 256, kRows), 256, 0, st>>>(
                d_h_, d_ss_part_, lw.d_post_ln, d_xn_,
                nullptr, qa_blk_.q_tc, qa_blk_.ds, N_, eps_, 0);
        } else {
            int sk_o = sm75_matmul_splitk(lw.o_proj, qa_blk_, nullptr, d_o_, kRows, d_split_, st);
            k_df2_conv_rms_quant<<<kRows, 256, 0, st>>>(
                (sk_o > 1) ? d_split_ : d_o_, sk_o, dyn_a, 256, 512, sk_akp, lw.d_base_a + 2 * N_, d_h_,
                lw.d_post_ln, d_xn_,
                nullptr, qa_blk_.q_tc, qa_blk_.ds, N_, group_, eps_, 1);
        }

        int sk_mkp = mat_dyn_t8(lw.mkp, qa_blk_, d_dyn_, d_split_dyn_);
        const float* dyn_m = (sk_mkp > 1) ? d_split_dyn_ : d_dyn_;
        k_df2_conv_quant<<<dim3((N_ >> 5) / 8, kRows), 256, 0, st>>>(
            d_xn_, dyn_m, 512, sk_mkp, lw.d_base_m, N_, group_,
            nullptr, qa_blk_.q_tc, qa_blk_.ds, kRows);
        df2_gu_swiglu_quant_q4_0(lw.gu, qa_blk_, qa_i_, I_, st);

        const float* next_ln = (l + 1 < L_) ? layers_[l + 1].d_in_ln : d_final_norm_;
        float* next_out = (l + 1 < L_) ? d_xn_ : nullptr;
        if (lw.down.fmt == Sm75Format::Q4_0) {
            df2_mat_conv_res_q4_0_t8(lw.down, qa_i_, dyn_m, 256, 512, sk_mkp,
                                     lw.d_base_m + 2 * N_, d_h_, d_ss_part_, group_, st);
            const int rshift = (l + 1 < L_) ? 0 : 1;
            const int nrows  = (l + 1 < L_) ? kRows : kDrafts;
            k_df2_rms_quant_hiocc<<<dim3(N_ / 256, nrows), 256, 0, st>>>(
                d_h_, d_ss_part_, next_ln, next_out,
                nullptr, qa_blk_.q_tc, qa_blk_.ds, N_, eps_, rshift);
        } else {
            int sk_dn = sm75_matmul_splitk(lw.down, qa_i_, nullptr, d_mlp_, kRows, d_split_, st);
            k_df2_conv_rms_quant<<<kRows, 256, 0, st>>>(
                (sk_dn > 1) ? d_split_ : d_mlp_, sk_dn, dyn_m, 256, 512, sk_mkp, lw.d_base_m + 2 * N_, d_h_,
                next_ln, next_out,
                nullptr, qa_blk_.q_tc, qa_blk_.ds, N_, group_, eps_, (l + 1 < L_) ? 1 : 2);
        }
    }

    int sk_sel = sm75_matmul_splitk(sel_proj_w_, qa_blk_, nullptr, d_hsel_, kDrafts, d_split_, st);
    df2_lm_topk16_sm75(*lm_head_, qa_blk_, d_top_cval_, d_top_cidx_, g_df2_top_blocks, st);
    if (g_df2_top_blocks <= 272) {
        k_df2_topk_merge<272><<<kDrafts, 256, 0, st>>>(d_top_cval_, d_top_cidx_, d_top_val_, d_top_tok_,
                                                       draft_en_cnt_, draft_cjk_start_, draft_cjk_cnt_, kCoreSpecStart, g_df2_top_blocks);
    } else if (g_df2_top_blocks <= 336) {
        k_df2_topk_merge<336><<<kDrafts, 256, 0, st>>>(d_top_cval_, d_top_cidx_, d_top_val_, d_top_tok_,
                                                       draft_en_cnt_, draft_cjk_start_, draft_cjk_cnt_, kCoreSpecStart, g_df2_top_blocks);
    } else if (g_df2_top_blocks <= 448) {
        k_df2_topk_merge<448><<<kDrafts, 256, 0, st>>>(d_top_cval_, d_top_cidx_, d_top_val_, d_top_tok_,
                                                       draft_en_cnt_, draft_cjk_start_, draft_cjk_cnt_, kCoreSpecStart, g_df2_top_blocks);
    } else {
        k_df2_topk_merge<kDf2TopBlocksMax><<<kDrafts, 256, 0, st>>>(d_top_cval_, d_top_cidx_, d_top_val_, d_top_tok_,
                                                                    draft_en_cnt_, draft_cjk_start_, draft_cjk_cnt_, kCoreSpecStart, g_df2_top_blocks);
    }
    const float* hp_src = (sk_sel > 1) ? d_split_ : d_hsel_;
    if (cb_is_q4_) {
        k_df2_select<true><<<1, 256, 0, st>>>(
            hp_src, sk_sel, d_top_val_, d_top_tok_, d_pred_cb_, d_succ_cb_,
            rank_, kDrafts, d_meta_ + 2, d_out_tok_, d_out_prob_, d_sel_sc_, d_hsel_);
        k_df2_select_cont<true><<<8, 256, 0, st>>>(
            d_hsel_, 1, d_top_val_, d_top_tok_, d_pred_cb_, d_succ_cb_,
            rank_, kDrafts, d_out_tok_, d_out_prob_);
    } else {
        k_df2_select<false><<<1, 256, 0, st>>>(
            hp_src, sk_sel, d_top_val_, d_top_tok_, d_pred_cb_, d_succ_cb_,
            rank_, kDrafts, d_meta_ + 2, d_out_tok_, d_out_prob_, d_sel_sc_, d_hsel_);
        k_df2_select_cont<false><<<8, 256, 0, st>>>(
            d_hsel_, 1, d_top_val_, d_top_tok_, d_pred_cb_, d_succ_cb_,
            rank_, kDrafts, d_out_tok_, d_out_prob_);
    }
    return true;
}

bool Dflash2Sm75::ensure_graph(int n_ctx, const float* d_taps_packed) {
    if (n_ctx < 0 || n_ctx > 16) return false;
    if (captured_taps_ptr_ != nullptr && captured_taps_ptr_ != d_taps_packed) {
        for (int i = 0; i <= 16; ++i) {
            if (graphs_[i]) { cudaGraphExecDestroy(graphs_[i]); graphs_[i] = nullptr; }
        }
    }
    if (graphs_[n_ctx]) return true;
    captured_taps_ptr_ = d_taps_packed;

    cudaError_t ce = cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) { std::fprintf(stderr, "[dflash2] BeginCapture err: %s\n", cudaGetErrorString(ce)); return false; }
    if (n_ctx > 0) record_context_ops(d_taps_packed, n_ctx, s_);
    record_block_ops(s_);
    cudaGraph_t g = nullptr;
    ce = cudaStreamEndCapture(s_, &g);
    if (ce != cudaSuccess) { std::fprintf(stderr, "[dflash2] EndCapture(n_ctx=%d) err: %s\n", n_ctx, cudaGetErrorString(ce)); return false; }
    ce = cudaGraphInstantiate(&graphs_[n_ctx], g, 0);
    cudaGraphDestroy(g);
    if (ce != cudaSuccess) { std::fprintf(stderr, "[dflash2] Instantiate(n_ctx=%d) err: %s\n", n_ctx, cudaGetErrorString(ce)); return false; }
    ce = cudaGraphUpload(graphs_[n_ctx], s_);
    if (ce != cudaSuccess) { std::fprintf(stderr, "[dflash2] Upload(n_ctx=%d) err: %s\n", n_ctx, cudaGetErrorString(ce)); return false; }
    ce = cudaStreamSynchronize(s_);
    if (ce != cudaSuccess) { std::fprintf(stderr, "[dflash2] SyncCapture(n_ctx=%d) err: %s\n", n_ctx, cudaGetErrorString(ce)); return false; }
    return true;
}

bool Dflash2Sm75::ensure_ctx_graph(int n_ctx, const float* d_taps_packed) {
    if (n_ctx <= 0 || n_ctx > 16) return false;
    if (captured_ctx_taps_ptr_ != nullptr && captured_ctx_taps_ptr_ != d_taps_packed) {
        for (int i = 0; i <= 16; ++i) {
            if (ctx_graphs_[i]) { cudaGraphExecDestroy(ctx_graphs_[i]); ctx_graphs_[i] = nullptr; }
        }
    }
    if (ctx_graphs_[n_ctx]) return true;
    captured_ctx_taps_ptr_ = d_taps_packed;

    cudaError_t ce = cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) { std::fprintf(stderr, "[dflash2] CtxBeginCapture err: %s\n", cudaGetErrorString(ce)); return false; }
    record_context_ops(d_taps_packed, n_ctx, s_);
    cudaGraph_t g = nullptr;
    ce = cudaStreamEndCapture(s_, &g);
    if (ce != cudaSuccess) { std::fprintf(stderr, "[dflash2] CtxEndCapture(n_ctx=%d) err: %s\n", n_ctx, cudaGetErrorString(ce)); return false; }
    ce = cudaGraphInstantiate(&ctx_graphs_[n_ctx], g, 0);
    cudaGraphDestroy(g);
    if (ce != cudaSuccess) { std::fprintf(stderr, "[dflash2] CtxInstantiate(n_ctx=%d) err: %s\n", n_ctx, cudaGetErrorString(ce)); return false; }
    ce = cudaGraphUpload(ctx_graphs_[n_ctx], s_);
    if (ce != cudaSuccess) { std::fprintf(stderr, "[dflash2] CtxUpload(n_ctx=%d) err: %s\n", n_ctx, cudaGetErrorString(ce)); return false; }
    ce = cudaStreamSynchronize(s_);
    if (ce != cudaSuccess) { std::fprintf(stderr, "[dflash2] CtxSyncCapture(n_ctx=%d) err: %s\n", n_ctx, cudaGetErrorString(ce)); return false; }
    h_meta_inflight_ = 0;
    return true;
}

bool Dflash2Sm75::warmup_ctx_graphs(const float* d_taps_packed) {
    if (!ready_ || d_taps_packed == nullptr) return false;
    for (int nc = 1; nc <= 16; ++nc) {
        if (!ensure_ctx_graph(nc, d_taps_packed)) return false;
    }
    return true;
}

bool Dflash2Sm75::ingest_context(const float* d_taps_packed, int n_ctx, int pos0) {
    if (!ready_ || n_ctx <= 0 || n_ctx > 16) return true;
    // v17 Pillar IV-A: Zero-sync async context ingestion using 256-slot pinned meta ring!
    // Uses pre-captured ctx_graphs_[n_ctx] when warmed up (NEVER captures mid-generation -> 0 gt50 spikes!),
    // otherwise runs async eager record_context_ops (~0.15 ms, 0 stream sync)!
    if (h_meta_inflight_ >= 240) {
        cudaError_t ce = cudaStreamSynchronize(s_);
        if (ce != cudaSuccess) { std::fprintf(stderr, "[dflash2] ingest_context ring sync err: %s\n", cudaGetErrorString(ce)); return false; }
        h_meta_inflight_ = 0;
    }
    int32_t* slot = h_meta_ + (h_meta_slot_ * 4);
    h_meta_slot_ = (h_meta_slot_ + 1) & 255;
    ++h_meta_inflight_;
    slot[0] = pos0;
    slot[1] = pos0;
    slot[2] = 0;
    slot[3] = epoch_;
    cudaMemcpyAsync(d_meta_, slot, 16, cudaMemcpyHostToDevice, s_);
    if (ctx_graphs_[n_ctx] != nullptr && captured_ctx_taps_ptr_ == d_taps_packed) {
        cudaError_t ce = cudaGraphLaunch(ctx_graphs_[n_ctx], s_);
        if (ce != cudaSuccess) { std::fprintf(stderr, "[dflash2] CtxGraphLaunch(n=%d,pos=%d) err: %s\n", n_ctx, pos0, cudaGetErrorString(ce)); return false; }
    } else {
        record_context_ops(d_taps_packed, n_ctx, s_);
    }
    return true;
}

bool Dflash2Sm75::draft_round(const float* d_taps_packed, int n_ctx, int ctx_pos0,
                              int32_t anchor_tok, int anchor_pos,
                              int32_t out_toks[kDrafts], float out_probs[kDrafts],
                              double* out_ms, Dflash2TreeCands* out_tree,
                              Df2Top16* out_top16)
{
    if (!ready_ || n_ctx < 0 || n_ctx > 16) { std::fprintf(stderr, "[dflash2] bad draft_round ready=%d n_ctx=%d\n", (int)ready_, n_ctx); return false; }
    auto t0 = std::chrono::steady_clock::now();

    if (!ensure_graph(n_ctx, d_taps_packed)) return false;

    // 1. Gather anchor token embedding from RAM (< 0.5 us!)
    embed_ram_->gather(&anchor_tok, 1, h_anchor_emb_);
    int32_t* slot = h_meta_ + (h_meta_slot_ * 4);
    h_meta_slot_ = (h_meta_slot_ + 1) & 255;
    slot[0] = ctx_pos0;
    slot[1] = anchor_pos;
    slot[2] = anchor_tok;
    slot[3] = epoch_;

    // 2. Tiny async H2D (8 KB + 16 B) + single captured CUDA Graph launch + 160 B D2H!
    cudaMemcpyAsync(d_anchor_emb_, h_anchor_emb_, (size_t)N_ * 4, cudaMemcpyHostToDevice, s_);
    cudaMemcpyAsync(d_meta_,       slot,          16,             cudaMemcpyHostToDevice, s_);
    cudaError_t ce = cudaGraphLaunch(graphs_[n_ctx], s_);
    if (ce != cudaSuccess) { std::fprintf(stderr, "[dflash2] GraphLaunch(n_ctx=%d) err: %s\n", n_ctx, cudaGetErrorString(ce)); return false; }
    cudaMemcpyAsync(h_out_tok_,  d_out_tok_,  36 * 4, cudaMemcpyDeviceToHost, s_);
    cudaMemcpyAsync(h_out_prob_, d_out_prob_, 36 * 4, cudaMemcpyDeviceToHost, s_);
    if (out_top16 && h_top16_pin_) {
        cudaMemcpyAsync(h_top16_pin_->tok,    d_top_tok_, sizeof(h_top16_pin_->tok),    cudaMemcpyDeviceToHost, s_);
        cudaMemcpyAsync(h_top16_pin_->val,    d_top_val_, sizeof(h_top16_pin_->val),    cudaMemcpyDeviceToHost, s_);
        cudaMemcpyAsync(h_top16_pin_->sel_sc, d_sel_sc_,  sizeof(h_top16_pin_->sel_sc), cudaMemcpyDeviceToHost, s_);
    }
    ce = cudaStreamSynchronize(s_);
    if (ce != cudaSuccess) { std::fprintf(stderr, "[dflash2] draft_round sync(n_ctx=%d,pos=%d,tok=%d) err: %s\n", n_ctx, anchor_pos, anchor_tok, cudaGetErrorString(ce)); return false; }
    h_meta_inflight_ = 0;
    if (out_top16 && h_top16_pin_) {
        std::memcpy(out_top16, h_top16_pin_, sizeof(Df2Top16));
    }

    for (int i = 0; i < kDrafts; ++i) {
        out_toks[i] = h_out_tok_[i];
        out_probs[i] = h_out_prob_[i];
    }
    if (out_tree) {
        for (int k = 0; k < 5; ++k) {
            out_tree->alt_tok[k]  = h_out_tok_[7 + k];
            out_tree->alt_prob[k] = h_out_prob_[7 + k];
        }
        for (int k = 0; k < 3; ++k) {
            out_tree->alt0_next[k] = h_out_tok_[12 + k];
            out_tree->alt0_prob[k] = h_out_prob_[12 + k];
        }
        for (int k = 0; k < 2; ++k) {
            out_tree->alt1_next[k] = h_out_tok_[15 + k];
            out_tree->alt1_prob[k] = h_out_prob_[15 + k];
            out_tree->alt2_next[k] = h_out_tok_[17 + k];
            out_tree->alt2_prob[k] = h_out_prob_[17 + k];
        }
        out_tree->alt3_next = h_out_tok_[19];
        out_tree->alt3_prob = h_out_prob_[19];
        for (int p = 0; p < 4; ++p) {
            const int base = 20 + p * 4;
            out_tree->piv_depth[p]        = h_out_tok_[base + 0];
            out_tree->piv_tok[p]          = h_out_tok_[base + 1];
            out_tree->piv_prob[p]         = h_out_prob_[base + 1];
            out_tree->piv_next[p][0]      = h_out_tok_[base + 2];
            out_tree->piv_next_prob[p][0] = h_out_prob_[base + 2];
            out_tree->piv_next[p][1]      = h_out_tok_[base + 3];
            out_tree->piv_next_prob[p][1] = h_out_prob_[base + 3];
        }
    }
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

void Dflash2Sm75::profile_stages(const float* d_taps_packed, int n_ctx, int anchor_pos) {
    if (!ready_) return;
    h_meta_[0] = anchor_pos; h_meta_[1] = anchor_pos; h_meta_[2] = 0; h_meta_[3] = epoch_;
    cudaMemcpyAsync(d_meta_, h_meta_, 16, cudaMemcpyHostToDevice, s_);
    cudaStreamSynchronize(s_);
    auto ev_ms = [&](auto fn) -> double {
        for (int i = 0; i < 3; ++i) fn();
        cudaStreamSynchronize(s_);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a, s_);
        for (int i = 0; i < 20; ++i) fn();
        cudaEventRecord(b, s_);
        cudaStreamSynchronize(s_);
        float ms = 0; cudaEventElapsedTime(&ms, a, b);
        cudaEventDestroy(a); cudaEventDestroy(b);
        return ms / 20.0;
    };
    double t_ctx = (n_ctx > 0) ? ev_ms([&]() { record_context_ops(d_taps_packed, n_ctx, s_); }) : 0.0;
    double t_init = ev_ms([&]() {
        k_df2_init_block_rms_quant<<<kRows, 256, 0, s_>>>(d_anchor_emb_, d_mask_emb_, layers_[0].d_in_ln, d_h_, d_xn_, nullptr, qa_blk_.q_tc, qa_blk_.ds, N_, eps_);
    });
    double t_akp_conv = 0, t_qkv = 0, t_attn = 0, t_o_conv = 0, t_mkp_conv = 0, t_gu_sw = 0, t_dn_conv = 0;
    const LayerW& lw = layers_[0];
    int sk_akp = 1, sk_o = 1, sk_mkp = 1, sk_dn = 1;
    t_akp_conv = ev_ms([&]() {
        df2_mat_q4_0_t8_sk2(lw.akp, qa_blk_, d_split_dyn_, s_);
        k_df2_conv_quant<<<dim3((N_ >> 5) / 8, kRows), 256, 0, s_>>>(d_xn_, d_split_dyn_, 512, 2, lw.d_base_a, N_, group_, nullptr, qa_blk_.q_tc, qa_blk_.ds, kRows);
    }) * L_;
    t_qkv = ev_ms([&]() { df2_mat_q4_0_t8(lw.qkv, qa_blk_, d_qkv_, s_); }) * L_;
    t_attn = ev_ms([&]() {
        k_df2_norm_rope_qkv_blk<<<dim3(kRows, NH_ + NKV_), 128, 0, s_>>>(d_qkv_, lw.d_q_norm, lw.d_k_norm, d_meta_, d_rope_inv_, d_qn_, d_kblk_, d_vblk_, NH_, NKV_, eps_);
        k_df2_attn_split<<<dim3(NKV_, kDf2AttnChunks), 128, 0, s_>>>(d_qn_, d_kring_[0], d_vring_[0], d_kblk_, d_vblk_, d_ring_tag_, d_meta_, d_part_, kRing, window_, NH_, NKV_);
        k_df2_attn_merge_quant<<<dim3(kRows, NH_ / 2), 64, 0, s_>>>(d_part_, nullptr, qa_blk_.q_tc, qa_blk_.ds, NH_);
    }) * L_;
    t_o_conv = ev_ms([&]() {
        df2_mat_conv_res_q4_0_t8(lw.o_proj, qa_blk_, d_split_dyn_, 256, 512, 2, lw.d_base_a + 2 * N_, d_h_, d_ss_part_, group_, s_);
        k_df2_rms_quant_hiocc<<<dim3(N_ / 256, kRows), 256, 0, s_>>>(d_h_, d_ss_part_, lw.d_post_ln, d_xn_, nullptr, qa_blk_.q_tc, qa_blk_.ds, N_, eps_, 0);
    }) * L_;
    t_mkp_conv = ev_ms([&]() {
        df2_mat_q4_0_t8_sk2(lw.mkp, qa_blk_, d_split_dyn_, s_);
        k_df2_conv_quant<<<dim3((N_ >> 5) / 8, kRows), 256, 0, s_>>>(d_xn_, d_split_dyn_, 512, 2, lw.d_base_m, N_, group_, nullptr, qa_blk_.q_tc, qa_blk_.ds, kRows);
    }) * L_;
    t_gu_sw = ev_ms([&]() {
        df2_gu_swiglu_quant_q4_0(lw.gu, qa_blk_, qa_i_, I_, s_);
    }) * L_;
    t_dn_conv = ev_ms([&]() {
        df2_mat_conv_res_q4_0_t8(lw.down, qa_i_, d_split_dyn_, 256, 512, 2, lw.d_base_m + 2 * N_, d_h_, d_ss_part_, group_, s_);
        k_df2_rms_quant_hiocc<<<dim3(N_ / 256, kRows), 256, 0, s_>>>(d_h_, d_ss_part_, layers_[1].d_in_ln, d_xn_, nullptr, qa_blk_.q_tc, qa_blk_.ds, N_, eps_, 0);
    }) * L_;
    double t_lm = ev_ms([&]() {
        df2_lm_topk16_sm75(*lm_head_, qa_blk_, d_top_cval_, d_top_cidx_, g_df2_top_blocks, s_);
    });
    double t_topk = ev_ms([&]() {
        if (g_df2_top_blocks <= 272) {
            k_df2_topk_merge<272><<<kDrafts, 256, 0, s_>>>(d_top_cval_, d_top_cidx_, d_top_val_, d_top_tok_,
                                                           draft_en_cnt_, draft_cjk_start_, draft_cjk_cnt_, kCoreSpecStart, g_df2_top_blocks);
        } else if (g_df2_top_blocks <= 336) {
            k_df2_topk_merge<336><<<kDrafts, 256, 0, s_>>>(d_top_cval_, d_top_cidx_, d_top_val_, d_top_tok_,
                                                           draft_en_cnt_, draft_cjk_start_, draft_cjk_cnt_, kCoreSpecStart, g_df2_top_blocks);
        } else if (g_df2_top_blocks <= 448) {
            k_df2_topk_merge<448><<<kDrafts, 256, 0, s_>>>(d_top_cval_, d_top_cidx_, d_top_val_, d_top_tok_,
                                                           draft_en_cnt_, draft_cjk_start_, draft_cjk_cnt_, kCoreSpecStart, g_df2_top_blocks);
        } else {
            k_df2_topk_merge<kDf2TopBlocksMax><<<kDrafts, 256, 0, s_>>>(d_top_cval_, d_top_cidx_, d_top_val_, d_top_tok_,
                                                                        draft_en_cnt_, draft_cjk_start_, draft_cjk_cnt_, kCoreSpecStart, g_df2_top_blocks);
        }
    });
    double t_sel = ev_ms([&]() {
        int sk_sel = sm75_matmul_splitk(sel_proj_w_, qa_blk_, nullptr, d_hsel_, kDrafts, d_split_, s_);
        const float* hp_s = (sk_sel > 1) ? d_split_ : d_hsel_;
        k_df2_select<true><<<1, 256, 0, s_>>>(hp_s, sk_sel, d_top_val_, d_top_tok_, d_pred_cb_, d_succ_cb_, rank_, kDrafts, d_meta_ + 2, d_out_tok_, d_out_prob_, nullptr, d_hsel_);
        k_df2_select_cont<true><<<8, 256, 0, s_>>>(d_hsel_, 1, d_top_val_, d_top_tok_, d_pred_cb_, d_succ_cb_, rank_, kDrafts, d_out_tok_, d_out_prob_);
    });
    ensure_graph(n_ctx, d_taps_packed);
    double t_graph_gpu = ev_ms([&]() { cudaGraphLaunch(graphs_[n_ctx], s_); });
    double sum_s = t_ctx + t_init + t_akp_conv + t_qkv + t_attn + t_o_conv + t_mkp_conv + t_gu_sw + t_dn_conv + t_lm + t_topk + t_sel;
    std::fprintf(stderr, "\n=== [dflash2-sm75] Stage Profile (n_ctx=%d, pos=%d, vocab=%d) ===\n", n_ctx, anchor_pos, draft_vocab_);
    std::fprintf(stderr, "  ctx_update  : %.3f ms\n  init_blk    : %.3f ms\n  5x akp+conv : %.3f ms\n  5x qkv      : %.3f ms\n  5x attn     : %.3f ms\n  5x o+conv   : %.3f ms\n  5x mkp+conv : %.3f ms\n  5x gu+sw    : %.3f ms\n  5x dn+conv  : %.3f ms\n  draft_lm    : %.3f ms\n  topk_16     : %.3f ms\n  selector    : %.3f ms\n  SUM=%.3f ms | Graph GPU=%.3f ms\n",
                 t_ctx, t_init, t_akp_conv, t_qkv, t_attn, t_o_conv, t_mkp_conv, t_gu_sw, t_dn_conv, t_lm, t_topk, t_sel, sum_s, t_graph_gpu);
}

bool Dflash2Sm75::save_ring_snapshot(Df2RingSnapshot& out) const {
    if (!ready_) { out.valid = false; return false; }
    const size_t plane_b = (size_t)NKV_ * kRing * HD_ * sizeof(half);
    out.kv_bytes.resize((size_t)L_ * 2 * plane_b);
    out.ring_tag.resize(kRing);
    uint8_t* dst = out.kv_bytes.data();
    for (int l = 0; l < L_; ++l) {
        if (cudaMemcpyAsync(dst, d_kring_[l], plane_b, cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
        dst += plane_b;
        if (cudaMemcpyAsync(dst, d_vring_[l], plane_b, cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
        dst += plane_b;
    }
    if (cudaMemcpyAsync(out.ring_tag.data(), d_ring_tag_, (size_t)kRing * sizeof(int64_t), cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
    if (cudaStreamSynchronize(s_) != cudaSuccess) return false;
    out.epoch = epoch_;
    out.valid = true;
    return true;
}

bool Dflash2Sm75::restore_ring_snapshot(const Df2RingSnapshot& in) {
    if (!ready_ || !in.valid) return false;
    const size_t plane_b = (size_t)NKV_ * kRing * HD_ * sizeof(half);
    if (in.kv_bytes.size() != (size_t)L_ * 2 * plane_b || in.ring_tag.size() != (size_t)kRing) return false;
    ++epoch_;
    if (epoch_ > 1000000) epoch_ = 1;
    std::vector<int64_t> remapped(kRing, -1LL);
    const int64_t old_ep = (int64_t)in.epoch;
    const int64_t new_ep = (int64_t)epoch_;
    for (int i = 0; i < kRing; ++i) {
        int64_t tg = in.ring_tag[i];
        if (tg >= 0 && (tg >> 32) == old_ep) {
            remapped[i] = (new_ep << 32) | (tg & 0xFFFFFFFFLL);
        }
    }
    const uint8_t* src = in.kv_bytes.data();
    for (int l = 0; l < L_; ++l) {
        if (cudaMemcpyAsync(d_kring_[l], src, plane_b, cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
        src += plane_b;
        if (cudaMemcpyAsync(d_vring_[l], src, plane_b, cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
        src += plane_b;
    }
    if (cudaMemcpyAsync(d_ring_tag_, remapped.data(), (size_t)kRing * sizeof(int64_t), cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
    if (cudaStreamSynchronize(s_) != cudaSuccess) return false;
    return true;
}

} // namespace q4sm75
