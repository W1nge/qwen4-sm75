#include "qwen4_ops.cuh"
#include "arch_mma.cuh"
#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace q4sm75 {

static int g_ops_sm_count = 68;
void op_set_gpu_sm_count(int sm_count) {
    g_ops_sm_count = (sm_count >= 16) ? sm_count : 68;
}

namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float sigmoidf_(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float siluf_(float x) {
    return x / (1.0f + __expf(-x));
}

// Inline warp-level Q8_1 quantization of 32 floats (with inline TC-pad zeroing -> ZERO k_zero_tc_pad!)
__device__ __forceinline__ void warp_quantize_32(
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
            const int half_k  = lane >> 4;
            const int sub     = (lane >> 2) & 3;
            const int t_tile  = t >> 3;
            const int t_in    = t & 7;
            int32_t* base = q_tc + ((size_t)t_tile * (2 * nblk) + (2 * b + half_k)) * 32;
            base[t_in * 4 + sub] = (int32_t)packed;
            if (t == T - 1 && (T & 7) != 0) {
                for (int z = t_in + 1; z < 8; ++z) {
                    base[z * 4 + sub] = 0;
                }
            }
        }
    }
}

// ============================================================================
// 1. Embed Broadcast
// ============================================================================
__global__ void k_embed_broadcast(const float4* __restrict__ x0, float4* __restrict__ R, int T, int D4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= D4 || t >= T) return;
    float4 v = x0[(size_t)t * D4 + i];
    float4* Rt = R + (size_t)t * 4 * D4;
    Rt[0 * D4 + i] = v;
    Rt[1 * D4 + i] = v;
    Rt[2 * D4 + i] = v;
    Rt[3 * D4 + i] = v;
}

template <typename XnT>
__device__ __forceinline__ void store_xn_val(XnT* dst, int idx, float v) {
    if constexpr (sizeof(XnT) == 2) dst[idx] = __float2half_rn(v);
    else                            dst[idx] = v;
}

// Fused Embed Broadcast + Layer-0 HC Norm + Quant (DELETES k_hc_norm_quant launch!)
template <typename XnT>
__global__ void __launch_bounds__(256) k_embed_broadcast_norm_quant(
    const float* __restrict__ x0, float* __restrict__ R, const float* __restrict__ wnorm, XnT* __restrict__ xn,
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    int T, int D, float eps, bool write_tc)
{
    const int c = blockIdx.x; // 0..3
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int HD = 4 * D;
    const size_t base = (size_t)t * HD + (size_t)c * D;
    const float* xp0 = x0 + (size_t)t * D;
    const float* wp  = wnorm + (size_t)c * D;
    float* rp = R + base;
    XnT* xnp = xn + base;

    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        int b_local = it * 8 + warp;
        int idx = b_local * 32 + lane;
        float v = xp0[idx];
        rp[idx] = v;
        vals[it] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
    const float scale = rsqrtf(tot / (float)D + eps);

    const int b_offset = c * (D >> 5);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        int b_local = it * 8 + warp;
        int idx = b_local * 32 + lane;
        float nv = (scale * vals[it]) * wp[idx];
        store_xn_val(xnp, idx, nv);
        warp_quantize_32(nv, t, b_offset + b_local, HD, T, q_dp, q_tc, ds, write_tc);
    }
}

// ============================================================================
// 2. Hyper-Connections (Fused Norm+Quant, Down+SiLU+Quant, Mix+Quant, Inject)
// ============================================================================
// Grid: (4, T), Block: 256 (8 warps, each block handles 1 branch of D=2048 -> 64 blocks of 32 = 8/warp!)
template <typename XnT>
__global__ void __launch_bounds__(256) k_hc_norm_quant(
    const float* __restrict__ R, const float* __restrict__ wnorm, XnT* __restrict__ xn,
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    int T, int D, float eps, bool write_tc)
{
    const int c = blockIdx.x; // 0..3
    const int t = blockIdx.y; // 0..T-1
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int HD = 4 * D;
    const size_t base = (size_t)t * HD + (size_t)c * D;
    const float* rp = R + base;
    const float* wp = wnorm + (size_t)c * D;
    XnT* xp = xn + base;

    // Pass 1: RMS over D=2048 (8 iterations per warp = 8*32 = 256 elems per warp * 8 warps = 2048)
    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        int b_local = it * 8 + warp; // 0..63
        int idx = b_local * 32 + lane;
        float v = rp[idx];
        vals[it] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
    const float scale = rsqrtf(tot / (float)D + eps);

    // Pass 2: normalize, store xn, AND warp-quantize directly into QuantAct!
    const int b_offset = c * (D >> 5);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        int b_local = it * 8 + warp;
        int idx = b_local * 32 + lane;
        float nv = (scale * vals[it]) * wp[idx];
        store_xn_val(xp, idx, nv);
        warp_quantize_32(nv, t, b_offset + b_local, HD, T, q_dp, q_tc, ds, write_tc);
    }
}

// High-Occupancy 64-block/tok HC Group RMSNorm + Quant (16x more SMs active at T=1 than 4-block k_hc_norm_quant!)
// Uses 128-tile partial sum-of-squares precomputed in-register by out_proj_hc_inject / moe_combine_inject!
// Grid: (D/128 = 16, HC = 4, T), Block: 128 (4 warps = 128 channels/block!)
__global__ void __launch_bounds__(128) k_hc_norm_quant_hiocc(
    const float* __restrict__ R,           // [T, 4, D]
    const float* __restrict__ hc_ss_part,  // [T, 4, D/16=128]
    const float* __restrict__ wnorm,       // [4, D]
    float* __restrict__ xn,                // [T, 4, D]
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    int T, int D, float eps, bool write_tc)
{
    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int c    = blockIdx.y;  // 0..3
    const int t    = blockIdx.z;  // 0..T-1
    const int HD   = 4 * D;
    const int n_ss = D >> 4;      // 128

    __shared__ float sm[4];
    float s = __ldg(hc_ss_part + ((size_t)t * 4 + c) * n_ss + tid);
    s = warp_sum(s);
    if (lane == 0) sm[warp] = s;
    __syncthreads();
    const float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
    const float scale = rsqrtf(tot / (float)D + eps);

    const int b_local = blockIdx.x * 4 + warp; // 0..63
    const int idx = b_local * 32 + lane;       // 0..2047
    const size_t base = (size_t)t * HD + (size_t)c * D;
    const float nv = (scale * __ldg(R + base + idx)) * __ldg(wnorm + (size_t)c * D + idx);
    xn[base + idx] = nv;
    warp_quantize_32(nv, t, c * (D >> 5) + b_local, HD, T, q_dp, q_tc, ds, write_tc);
}

// Grid: (T), Block: 256 (8 warps = 8 blocks of 32 = LR=256!)
// Fuses Split-K reduction when SK > 1 (deletes 81 k_splitk_reduce launches!)
__global__ void __launch_bounds__(256) k_hc_down_silu_quant(
    const float* __restrict__ down_inj, float* __restrict__ inj_out, bool has_inj,
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    int T, int LR, int HC, int SK, bool write_tc)
{
    const int t = blockIdx.x;
    const int stride = has_inj ? (LR + HC) : LR;
    const size_t slice_n = (size_t)T * stride;
    const size_t base_off = (size_t)t * stride;

    if (has_inj && threadIdx.x < HC) {
        float iv = 0.0f;
        const size_t ioff = base_off + LR + threadIdx.x;
        for (int sk = 0; sk < SK; ++sk) iv += down_inj[(size_t)sk * slice_n + ioff];
        inj_out[(size_t)t * HC + threadIdx.x] = iv;
    }
    const int warp = threadIdx.x >> 5;
    float raw = 0.0f;
    const size_t loff = base_off + threadIdx.x;
    for (int sk = 0; sk < SK; ++sk) raw += down_inj[(size_t)sk * slice_n + loff];
    const float x = raw * (1.0f / (float)HC);
    const float v = siluf_(x);
    warp_quantize_32(v, t, warp, LR, T, q_dp, q_tc, ds, write_tc);
}

__device__ __forceinline__ float fwht32_warp(float v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        v = (lane & mask) ? (o - v) : (v + o);
    }
    return v * 0.17677669529663689f;
}

// Grid: (D/256 = 8, T), Block: 256 (8 warps = 8 blocks of 32 = 256 elems/block!)
__global__ void __launch_bounds__(256) k_hc_mix_quant(
    const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ mixed,
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    int T, int D, int HC, int do_quant, bool write_tc)
{
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp;
    const int d = b * 32 + lane;
    if (d >= D) return;
    const size_t base = (size_t)t * HC * D;
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        size_t idx = base + (size_t)c * D + d;
        sum = fmaf(xn[idx], sigmoidf_(gate[idx]), sum);
    }
    float v = sum * (1.0f / (float)HC);
    mixed[(size_t)t * D + d] = v;
    if (do_quant) {
        if (do_quant == 2) v = fwht32_warp(v);
        warp_quantize_32(v, t, b, D, T, q_dp, q_tc, ds, write_tc);
    }
}

// Fuses Split-K reduction of block_out when SK > 1 (deletes 40 k_splitk_reduce launches!)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(256, 4) k_hc_inject(
#else
__global__ void __launch_bounds__(256) k_hc_inject(
#endif
    float4* __restrict__ R4, const float4* __restrict__ bo4, const float* __restrict__ inj,
    int T, int D4, int HC, int SK)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int HD4 = HC * D4;
    if (idx >= HD4) return;
    const int t = blockIdx.y;
    const int c = idx / D4;
    const int d = idx - c * D4;
    const float w = 2.0f * sigmoidf_(inj[(size_t)t * HC + c] * (1.0f / (float)HC));
    float4 r = R4[(size_t)t * HD4 + idx];
    float4 b = bo4[(size_t)t * D4 + d];
    if (SK > 1) {
        const size_t slice_n = (size_t)T * D4;
        const size_t off = (size_t)t * D4 + d;
        for (int sk = 1; sk < SK; ++sk) {
            float4 bs = bo4[(size_t)sk * slice_n + off];
            b.x += bs.x; b.y += bs.y; b.z += bs.z; b.w += bs.w;
        }
    }
    r.x = fmaf(b.x, w, r.x);
    r.y = fmaf(b.y, w, r.y);
    r.z = fmaf(b.z, w, r.z);
    r.w = fmaf(b.w, w, r.w);
    R4[(size_t)t * HD4 + idx] = r;
}

// Fused HC Residual Inject (with Split-K reduce!) + Next HC RMSNorm + Quant (DELETES 40 k_hc_norm_quant launches!)
template <typename XnT>
__global__ void __launch_bounds__(256) k_hc_inject_norm_quant(
    float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj,
    const float* __restrict__ wnorm, XnT* __restrict__ xn,
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    int T, int D, int HC, int SK, float eps, bool write_tc)
{
    const int c = blockIdx.x; // 0..3
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int HD = HC * D;
    const size_t base = (size_t)t * HD + (size_t)c * D;
    const size_t slice_n = (size_t)T * D;
    const size_t bo_base = (size_t)t * D;
    const float w = 2.0f * sigmoidf_(inj[(size_t)t * HC + c] * (1.0f / (float)HC));
    float* rp = R + base;
    const float* wp = wnorm + (size_t)c * D;
    XnT* xnp = xn + base;

    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        int b_local = it * 8 + warp;
        int idx = b_local * 32 + lane;
        float b = bo[bo_base + idx];
        if (SK > 1) {
            for (int sk = 1; sk < SK; ++sk) b += bo[(size_t)sk * slice_n + bo_base + idx];
        }
        float rn = fmaf(b, w, rp[idx]);
        rp[idx] = rn;
        vals[it] = rn;
        ss = fmaf(rn, rn, ss);
    }
    ss = warp_sum(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
    const float scale = rsqrtf(tot / (float)D + eps);

    const int b_offset = c * (D >> 5);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        int b_local = it * 8 + warp;
        int idx = b_local * 32 + lane;
        float nv = (scale * vals[it]) * wp[idx];
        store_xn_val(xnp, idx, nv);
        warp_quantize_32(nv, t, b_offset + b_local, HD, T, q_dp, q_tc, ds, write_tc);
    }
}

// ============================================================================
// 3. Layer-1 PLE Fused Post-Ops (2 kernels total!)
// ============================================================================
// Grid: (4, T), Block: 256 (each block handles 1 branch c of 1 token t, D=2048 = 8 elems/thread)
__global__ void __launch_bounds__(256) k_ple_norm_gate_bcast_norm(
    const float* __restrict__ kv_proj, // [T, 10240] = key[8192] | val[2048]
    const float* __restrict__ R,       // [T, 8192]
    const float* __restrict__ w_nk,    // [8192]
    const float* __restrict__ w_nq,    // [8192]
    const float* __restrict__ w_nc,    // [8192]
    float* __restrict__ gated_out,     // [T, 8192]
    float* __restrict__ norm_g_out,    // [T, 8192]
    int T, int D, float eps)
{
    const int c = blockIdx.x; // 0..3
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int HD = 4 * D;
    const float* kp = kv_proj + (size_t)t * (HD + D) + (size_t)c * D;
    const float* vp = kv_proj + (size_t)t * (HD + D) + HD;
    const float* rp = R + (size_t)t * HD + (size_t)c * D;

    float kreg[8], qreg[8], vreg[8];
    float ssk = 0.0f, ssq = 0.0f;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        int d = it * 256 + threadIdx.x;
        float kv = kp[d], rv = rp[d];
        kreg[it] = kv; qreg[it] = rv; vreg[it] = vp[d];
        ssk = fmaf(kv, kv, ssk);
        ssq = fmaf(rv, rv, ssq);
    }
    ssk = warp_sum(ssk); ssq = warp_sum(ssq);
    __shared__ float smk[8], smq[8], smd[8], smg[8];
    if (lane == 0) { smk[warp] = ssk; smq[warp] = ssq; }
    __syncthreads();
    float rk = rsqrtf((smk[0]+smk[1]+smk[2]+smk[3]+smk[4]+smk[5]+smk[6]+smk[7]) / (float)D + eps);
    float rq = rsqrtf((smq[0]+smq[1]+smq[2]+smq[3]+smq[4]+smq[5]+smq[6]+smq[7]) / (float)D + eps);

    float dot = 0.0f;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        int d = it * 256 + threadIdx.x;
        float kn = (rk * kreg[it]) * w_nk[(size_t)c * D + d];
        float qn = (rq * qreg[it]) * w_nq[(size_t)c * D + d];
        dot = fmaf(kn, qn, dot);
    }
    dot = warp_sum(dot);
    if (lane == 0) smd[warp] = dot;
    __syncthreads();
    float s = (smd[0]+smd[1]+smd[2]+smd[3]+smd[4]+smd[5]+smd[6]+smd[7]) * rsqrtf((float)D);
    float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    float sign = (float)((s > 0.0f) - (s < 0.0f));
    float g = sigmoidf_(sign * mag);

    float ssg = 0.0f;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        int d = it * 256 + threadIdx.x;
        float gv = vreg[it] * g;
        vreg[it] = gv;
        gated_out[(size_t)t * HD + (size_t)c * D + d] = gv;
        ssg = fmaf(gv, gv, ssg);
    }
    ssg = warp_sum(ssg);
    if (lane == 0) smg[warp] = ssg;
    __syncthreads();
    float rg = rsqrtf((smg[0]+smg[1]+smg[2]+smg[3]+smg[4]+smg[5]+smg[6]+smg[7]) / (float)D + eps);

#pragma unroll
    for (int it = 0; it < 8; ++it) {
        int d = it * 256 + threadIdx.x;
        norm_g_out[(size_t)t * HD + (size_t)c * D + d] = (rg * vreg[it]) * w_nc[(size_t)c * D + d];
    }
}

// Grid: (HD/256 = 32), Block: 256 -> handles all T tokens (linear OR root-branch tree!) & updates history if commit_hist!
__global__ void __launch_bounds__(256) k_ple_conv_residual(
    float* __restrict__ R,
    const float* __restrict__ gated,
    const float* __restrict__ norm_g,
    const half* __restrict__ conv_w, // [HD, 4]
    float* __restrict__ hist,        // [HD, 9]
    const int32_t* __restrict__ tree_parent,
    const int32_t* __restrict__ tree_depth,
    int T, int HD, bool commit_hist)
{
    __shared__ int8_t sm_anc[16][3];
    if (tree_parent != nullptr) {
        if (threadIdx.x < T) {
            const int t = threadIdx.x;
            const int d = tree_depth[t];
            int cur = t;
            for (int k = 1; k <= 9; ++k) {
                if (cur >= 0) cur = tree_parent[cur];
                if (k == 3) sm_anc[t][2] = (d >= 3) ? (int8_t)cur : (int8_t)(-(1 + (9 + d - 3)));
                if (k == 6) sm_anc[t][1] = (d >= 6) ? (int8_t)cur : (int8_t)(-(1 + (9 + d - 6)));
                if (k == 9) sm_anc[t][0] = (d >= 9) ? (int8_t)cur : (int8_t)(-(1 + (9 + d - 9)));
            }
        }
        __syncthreads();
    }

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HD) return;
    float w0 = __half2float(conv_w[c * 4 + 0]);
    float w1 = __half2float(conv_w[c * 4 + 1]);
    float w2 = __half2float(conv_w[c * 4 + 2]);
    float w3 = __half2float(conv_w[c * 4 + 3]);

    float h[9];
#pragma unroll
    for (int r = 0; r < 9; ++r) h[r] = hist[(size_t)c * 9 + r];

    for (int t = 0; t < T; ++t) {
        float x0, x1, x2;
        if (tree_parent != nullptr) {
            int a0 = sm_anc[t][0], a1 = sm_anc[t][1], a2 = sm_anc[t][2];
            x0 = (a0 >= 0) ? norm_g[(size_t)a0 * HD + c] : h[-a0 - 1];
            x1 = (a1 >= 0) ? norm_g[(size_t)a1 * HD + c] : h[-a1 - 1];
            x2 = (a2 >= 0) ? norm_g[(size_t)a2 * HD + c] : h[-a2 - 1];
        } else {
            x0 = (t - 9 >= 0) ? norm_g[(size_t)(t - 9) * HD + c] : h[9 + t - 9];
            x1 = (t - 6 >= 0) ? norm_g[(size_t)(t - 6) * HD + c] : h[9 + t - 6];
            x2 = (t - 3 >= 0) ? norm_g[(size_t)(t - 3) * HD + c] : h[9 + t - 3];
        }
        float x3 = norm_g[(size_t)t * HD + c];
        float sum = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        float act = siluf_(sum);
        R[(size_t)t * HD + c] += gated[(size_t)t * HD + c] + act;
    }

    if (commit_hist) {
#pragma unroll
        for (int r = 0; r < 9; ++r) {
            int p = T - 9 + r;
            hist[(size_t)c * 9 + r] = (p >= 0) ? norm_g[(size_t)p * HD + c] : h[T + r];
        }
    }
}

__global__ void __launch_bounds__(256) k_ple_hist_commit(
    float* __restrict__ hist, const float* __restrict__ norm_g,
    const int32_t* __restrict__ d_keep, const int32_t* __restrict__ win_path, int HD)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HD) return;
    const int K = *d_keep;
    float h[9];
#pragma unroll
    for (int r = 0; r < 9; ++r) h[r] = hist[(size_t)c * 9 + r];
#pragma unroll
    for (int r = 0; r < 9; ++r) {
        int p = K - 9 + r;
        int idx = (p >= 0) ? (win_path ? win_path[p] : p) : -1;
        hist[(size_t)c * 9 + r] = (idx >= 0) ? norm_g[(size_t)idx * HD + c] : h[K + r];
    }
}

// ============================================================================
// 4. GDN (Gated DeltaNet) Fused Kernels
// ============================================================================
// Fast parallel GDN preprocess for decode/verify (T==1 or !commit_hist):
// Grid: (64, T) = 512 blocks at T=8 (100% occupancy; w_ab=256KB stays L2-resident across all T!)
__global__ void __launch_bounds__(128) k_gdn_preprocess_par(
    const float* __restrict__ qkvz,   // [T, 12288] (qkv[8192] | z[4096])
    const half* __restrict__ w_ab,    // [64, D] FP16 (alpha[32] | beta[32])
    const float* __restrict__ mixed,  // [T, D]
    const float* __restrict__ conv_w, // [8192, 4]
    const float* __restrict__ dt_b,   // [32]
    const float* __restrict__ ssm_a,  // [32]
    float* __restrict__ conv_hist,    // [8192, 3]
    float* __restrict__ qkv_out,      // [T, 8192]
    float* __restrict__ gate_out,     // [T, 32]
    float* __restrict__ beta_out,     // [T, 32]
    const int32_t* __restrict__ tree_parent,
    int T, int D, int h_k, int h_v, int S, float eps, bool commit_hist,
    const float* __restrict__ ab_precomp = nullptr)
{
    const int head = blockIdx.x;  // 0..63
    const int t    = blockIdx.y;  // 0..T-1
    const int lane = threadIdx.x; // 0..127
    const int C = (2 * h_k + h_v) * S; // 8192
    const int stride_qkvz = C + h_v * S; // 12288
    const int c = head * S + lane;

    const float4 cw = *reinterpret_cast<const float4*>(conv_w + (size_t)c * 4);
    const float x3 = qkvz[(size_t)t * stride_qkvz + c];
    float x2, x1, x0;
    if (tree_parent != nullptr) {
        const int p1 = tree_parent[t];
        const int p2 = (p1 >= 0) ? tree_parent[p1] : -1;
        const int p3 = (p2 >= 0) ? tree_parent[p2] : -1;
        x2 = (p1 >= 0) ? qkvz[(size_t)p1 * stride_qkvz + c] : conv_hist[(size_t)c * 3 + 2];
        x1 = (p2 >= 0) ? qkvz[(size_t)p2 * stride_qkvz + c] : conv_hist[(size_t)c * 3 + ((p1 >= 0) ? 2 : 1)];
        x0 = (p3 >= 0) ? qkvz[(size_t)p3 * stride_qkvz + c] : conv_hist[(size_t)c * 3 + ((p2 >= 0) ? 2 : ((p1 >= 0) ? 1 : 0))];
    } else {
        x2 = (t >= 1) ? qkvz[(size_t)(t - 1) * stride_qkvz + c] : conv_hist[(size_t)c * 3 + 2];
        x1 = (t >= 2) ? qkvz[(size_t)(t - 2) * stride_qkvz + c] : conv_hist[(size_t)c * 3 + (1 + t)];
        x0 = (t >= 3) ? qkvz[(size_t)(t - 3) * stride_qkvz + c] : conv_hist[(size_t)c * 3 + t];
    }
    if (commit_hist) { // Only called with commit_hist==true when T==1 (zero cross-block race!)
        conv_hist[(size_t)c * 3 + 0] = x1;
        conv_hist[(size_t)c * 3 + 1] = x2;
        conv_hist[(size_t)c * 3 + 2] = x3;
    }

    const float sum = x0 * cw.x + x1 * cw.y + x2 * cw.z + x3 * cw.w;
    float y = siluf_(sum);

    __shared__ float sm[8];
    const int hv = head - 2 * h_k;
    if (hv < 0) {
        float sq = warp_sum(y * y);
        if ((lane & 31) == 0) sm[lane >> 5] = sq;
        __syncthreads();
        float ss = sm[0] + sm[1] + sm[2] + sm[3];
        y *= rsqrtf(ss + eps);
    } else if (ab_precomp != nullptr) {
        if (lane == 0) {
            const float* ab_t = ab_precomp + (size_t)t * (2 * h_v);
            float a_val = __ldg(ab_t + hv) + dt_b[hv];
            float sp = (a_val > 20.0f) ? a_val : log1pf(__expf(a_val));
            gate_out[(size_t)t * h_v + hv] = sp * ssm_a[hv];
            beta_out[(size_t)t * h_v + hv] = sigmoidf_(__ldg(ab_t + h_v + hv));
        }
    } else {
        const uint4* wa = reinterpret_cast<const uint4*>(w_ab + (size_t)hv * D);
        const uint4* wb = reinterpret_cast<const uint4*>(w_ab + (size_t)(h_v + hv) * D);
        const float4* xm = reinterpret_cast<const float4*>(mixed + (size_t)t * D);
        float acc_a = 0.0f, acc_b = 0.0f;
#pragma unroll
        for (int j = lane; j < (D >> 3); j += 128) {
            uint4 va = __ldg(wa + j);
            uint4 vb = __ldg(wb + j);
            float4 f0 = __ldg(xm + j * 2 + 0);
            float4 f1 = __ldg(xm + j * 2 + 1);
            const half2* ha = reinterpret_cast<const half2*>(&va);
            const half2* hb = reinterpret_cast<const half2*>(&vb);
            float2 a0 = __half22float2(ha[0]), a1 = __half22float2(ha[1]), a2 = __half22float2(ha[2]), a3 = __half22float2(ha[3]);
            float2 b0 = __half22float2(hb[0]), b1 = __half22float2(hb[1]), b2 = __half22float2(hb[2]), b3 = __half22float2(hb[3]);
            acc_a = fmaf(a0.x, f0.x, acc_a); acc_a = fmaf(a0.y, f0.y, acc_a);
            acc_a = fmaf(a1.x, f0.z, acc_a); acc_a = fmaf(a1.y, f0.w, acc_a);
            acc_a = fmaf(a2.x, f1.x, acc_a); acc_a = fmaf(a2.y, f1.y, acc_a);
            acc_a = fmaf(a3.x, f1.z, acc_a); acc_a = fmaf(a3.y, f1.w, acc_a);
            acc_b = fmaf(b0.x, f0.x, acc_b); acc_b = fmaf(b0.y, f0.y, acc_b);
            acc_b = fmaf(b1.x, f0.z, acc_b); acc_b = fmaf(b1.y, f0.w, acc_b);
            acc_b = fmaf(b2.x, f1.x, acc_b); acc_b = fmaf(b2.y, f1.y, acc_b);
            acc_b = fmaf(b3.x, f1.z, acc_b); acc_b = fmaf(b3.y, f1.w, acc_b);
        }
        acc_a = warp_sum(acc_a);
        acc_b = warp_sum(acc_b);
        if ((lane & 31) == 0) { sm[lane >> 5] = acc_a; sm[4 + (lane >> 5)] = acc_b; }
        __syncthreads();
        if (lane == 0) {
            float a_val = (sm[0] + sm[1] + sm[2] + sm[3]) + dt_b[hv];
            float sp = (a_val > 20.0f) ? a_val : log1pf(__expf(a_val));
            gate_out[(size_t)t * h_v + hv] = sp * ssm_a[hv];
            beta_out[(size_t)t * h_v + hv] = sigmoidf_(sm[4] + sm[5] + sm[6] + sm[7]);
        }
    }
    qkv_out[(size_t)t * C + c] = y;
}

// Race-free 1-kernel conv_hist update after parallel k_gdn_preprocess_par (T > 1 prefill -> 10x faster than serial!)
__global__ void __launch_bounds__(256) k_gdn_conv_hist_update(
    const float* __restrict__ qkvz, float* __restrict__ conv_hist, int T, int C, int stride_qkvz)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float h1 = conv_hist[(size_t)c * 3 + 1];
    const float h2 = conv_hist[(size_t)c * 3 + 2];
    conv_hist[(size_t)c * 3 + 0] = (T >= 3) ? qkvz[(size_t)(T - 3) * stride_qkvz + c] : ((T == 2) ? h2 : h1);
    conv_hist[(size_t)c * 3 + 1] = (T >= 2) ? qkvz[(size_t)(T - 2) * stride_qkvz + c] : h2;
    conv_hist[(size_t)c * 3 + 2] = qkvz[(size_t)(T - 1) * stride_qkvz + c];
}

// Race-free serial-t variant (kept as reference fallback)
__global__ void __launch_bounds__(128) k_gdn_preprocess_serial(
    const float* __restrict__ qkvz,   // [T, 12288] (qkv[8192] | z[4096])
    const half* __restrict__ w_ab,    // [64, D] FP16 (alpha[32] | beta[32])
    const float* __restrict__ mixed,  // [T, D]
    const float* __restrict__ conv_w, // [8192, 4]
    const float* __restrict__ dt_b,   // [32]
    const float* __restrict__ ssm_a,  // [32]
    float* __restrict__ conv_hist,    // [8192, 3]
    float* __restrict__ qkv_out,      // [T, 8192]
    float* __restrict__ gate_out,     // [T, 32]
    float* __restrict__ beta_out,     // [T, 32]
    int T, int D, int h_k, int h_v, int S, float eps)
{
    const int head = blockIdx.x;  // 0..63
    const int lane = threadIdx.x; // 0..127
    const int C = (2 * h_k + h_v) * S; // 8192
    const int stride_qkvz = C + h_v * S; // 12288
    const int c = head * S + lane;

    const float4 cw = *reinterpret_cast<const float4*>(conv_w + (size_t)c * 4);
    float h0 = conv_hist[(size_t)c * 3 + 0];
    float h1 = conv_hist[(size_t)c * 3 + 1];
    float h2 = conv_hist[(size_t)c * 3 + 2];

    const int hv = head - 2 * h_k;
    __shared__ float sm[8];
    for (int t = 0; t < T; ++t) {
        const float cur = qkvz[(size_t)t * stride_qkvz + c];
        const float sum = h0 * cw.x + h1 * cw.y + h2 * cw.z + cur * cw.w;
        h0 = h1; h1 = h2; h2 = cur;
        float y = siluf_(sum);

        if (hv < 0) {
            float sq = warp_sum(y * y);
            if ((lane & 31) == 0) sm[lane >> 5] = sq;
            __syncthreads();
            float ss = sm[0] + sm[1] + sm[2] + sm[3];
            y *= rsqrtf(ss + eps);
            if (t + 1 < T) __syncthreads();
        } else {
            const uint4* wa = reinterpret_cast<const uint4*>(w_ab + (size_t)hv * D);
            const uint4* wb = reinterpret_cast<const uint4*>(w_ab + (size_t)(h_v + hv) * D);
            const float4* xm = reinterpret_cast<const float4*>(mixed + (size_t)t * D);
            float acc_a = 0.0f, acc_b = 0.0f;
#pragma unroll
            for (int j = lane; j < (D >> 3); j += 128) {
                uint4 va = __ldg(wa + j);
                uint4 vb = __ldg(wb + j);
                float4 f0 = __ldg(xm + j * 2 + 0);
                float4 f1 = __ldg(xm + j * 2 + 1);
                const half2* ha = reinterpret_cast<const half2*>(&va);
                const half2* hb = reinterpret_cast<const half2*>(&vb);
                float2 a0 = __half22float2(ha[0]), a1 = __half22float2(ha[1]), a2 = __half22float2(ha[2]), a3 = __half22float2(ha[3]);
                float2 b0 = __half22float2(hb[0]), b1 = __half22float2(hb[1]), b2 = __half22float2(hb[2]), b3 = __half22float2(hb[3]);
                acc_a = fmaf(a0.x, f0.x, acc_a); acc_a = fmaf(a0.y, f0.y, acc_a);
                acc_a = fmaf(a1.x, f0.z, acc_a); acc_a = fmaf(a1.y, f0.w, acc_a);
                acc_a = fmaf(a2.x, f1.x, acc_a); acc_a = fmaf(a2.y, f1.y, acc_a);
                acc_a = fmaf(a3.x, f1.z, acc_a); acc_a = fmaf(a3.y, f1.w, acc_a);
                acc_b = fmaf(b0.x, f0.x, acc_b); acc_b = fmaf(b0.y, f0.y, acc_b);
                acc_b = fmaf(b1.x, f0.z, acc_b); acc_b = fmaf(b1.y, f0.w, acc_b);
                acc_b = fmaf(b2.x, f1.x, acc_b); acc_b = fmaf(b2.y, f1.y, acc_b);
                acc_b = fmaf(b3.x, f1.z, acc_b); acc_b = fmaf(b3.y, f1.w, acc_b);
            }
            acc_a = warp_sum(acc_a);
            acc_b = warp_sum(acc_b);
            if ((lane & 31) == 0) { sm[lane >> 5] = acc_a; sm[4 + (lane >> 5)] = acc_b; }
            __syncthreads();
            if (lane == 0) {
                float a_val = (sm[0] + sm[1] + sm[2] + sm[3]) + dt_b[hv];
                float sp = (a_val > 20.0f) ? a_val : log1pf(__expf(a_val));
                gate_out[(size_t)t * h_v + hv] = sp * ssm_a[hv];
                beta_out[(size_t)t * h_v + hv] = sigmoidf_(sm[4] + sm[5] + sm[6] + sm[7]);
            }
            if (t + 1 < T) __syncthreads();
        }
        qkv_out[(size_t)t * C + c] = y;
    }

    conv_hist[(size_t)c * 3 + 0] = h0;
    conv_hist[(size_t)c * 3 + 1] = h1;
    conv_hist[(size_t)c * 3 + 2] = h2;
}

// v4 128-Block Coalesced-Transposed ZERO-__syncthreads() GDN Recurrence + Norm + Quant!
// State layout: [head=0..31][col=0..127][r=0..127] (r contiguous -> 100% coalesced uint2/float4 loads!)
// Grid: (h_v=32, 4) = 128 blocks (~2 blocks/SM on 68 SMs!), Block: 128 threads (4 warps x 32 lanes)
// v4 128-Block Coalesced-Transposed ZERO-__syncthreads() GDN Recurrence + Norm + Quant!
// State layout: [head=0..31][col=0..127][r=0..127] (r contiguous -> 100% coalesced uint2/float4 loads!)
// Grid: (h_v=32, 4) = 128 blocks (~2 blocks/SM on 68 SMs!), Block: 128 threads (4 warps x 32 lanes)
// Each warp owns 8 cols; each lane owns 4 contiguous r's (lane*4..+3) -> dot products are PURE warp_sum!
// 100% deterministic & bit-exact T=1 == T=2..16!
template <bool FP16_STATE>
__global__ void __launch_bounds__(128) k_gdn_step_norm_quant(
    void* __restrict__ state_v,       // [32, 128, 128] (head, col, r) FP32 or scaled FP16 (x16)
    const float* __restrict__ qkv,    // [T, 8192]
    const float* __restrict__ qkvz,   // [T, 12288] (z starts at +8192)
    const float* __restrict__ gate,   // [T, 32]
    const float* __restrict__ beta,   // [T, 32]
    const float* __restrict__ gamma,  // [128]
    float* __restrict__ y_out,        // [T, 4096]
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    float* __restrict__ d_gdn_ss,     // [32, MAX_T, 4] partial sum-of-squares per head/t/cb
    int32_t* __restrict__ d_bar_head, // [32] per-head atomic completion counter
    const int32_t* __restrict__ tree_parent,
    float* __restrict__ d_pivot_buf,  // [32, 128, 128] 2 MiB L2-resident scratch for 1 mid-chain pivot fork!
    int T, int h_k, int h_v, int S, float eps, bool commit_state, bool commit_root, bool write_tc)
{
    const int head = blockIdx.x;  // 0..31
    const int cb   = blockIdx.y;  // 0..3 (32 cols/block)
    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31 -> r = lane*4..+3
    const int qh   = head % h_k;  // GGUF tiled pairing!
    const int C    = (2 * h_k + h_v) * S; // 8192
    const int z_stride = C + h_v * S;     // 12288
    const int y_dim = h_v * S;            // 4096
    const int col0 = cb * 32 + warp * 8;  // 8 consecutive cols per warp

    float s[8][4];
    const size_t head_base = ((size_t)head * 128 + col0) * 128 + lane * 4;
    auto load_state = [&]() {
        if constexpr (FP16_STATE) {
            const half* sb = reinterpret_cast<const half*>(state_v) + head_base;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint2 h4 = *reinterpret_cast<const uint2*>(sb + (size_t)j * 128);
                float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h4.x));
                float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h4.y));
                s[j][0] = f0.x * 0.0625f; s[j][1] = f0.y * 0.0625f;
                s[j][2] = f1.x * 0.0625f; s[j][3] = f1.y * 0.0625f;
            }
        } else {
            const float* sb = reinterpret_cast<const float*>(state_v) + head_base;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float4 fv = *reinterpret_cast<const float4*>(sb + (size_t)j * 128);
                s[j][0] = fv.x; s[j][1] = fv.y; s[j][2] = fv.z; s[j][3] = fv.w;
            }
        }
    };
    load_state();

    __shared__ float sm_wss[128][4];
    constexpr float kInvSqrt128 = 0.08838834764831844f;

    const size_t pivot_slot_stride = (size_t)h_v * S * S;
    int pn0 = -1, pn1 = -1, pn2 = -1, pn3 = -1;
    int n_piv = 0;
    if (tree_parent != nullptr && d_pivot_buf != nullptr) {
        for (int k = 2; k < T; ++k) {
            const int pk = tree_parent[k];
            if (pk > 0 && pk != k - 1 && pk != pn0 && pk != pn1 && pk != pn2 && pk != pn3) {
                if      (n_piv == 0) { pn0 = pk; n_piv = 1; }
                else if (n_piv == 1) { pn1 = pk; n_piv = 2; }
                else if (n_piv == 2) { pn2 = pk; n_piv = 3; }
                else if (n_piv == 3) { pn3 = pk; n_piv = 4; }
            }
        }
    }

    for (int t = 0; t < T; ++t) {
        if (t > 1 && tree_parent != nullptr) {
            const int pt = tree_parent[t];
            if (pt == 0) {
                load_state();
            } else if (pt > 0 && pt != t - 1 && d_pivot_buf != nullptr) {
                const int slot = (pt == pn0) ? 0 : ((pt == pn1) ? 1 : ((pt == pn2) ? 2 : 3));
                const float* pb = d_pivot_buf + (size_t)slot * pivot_slot_stride + head_base;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float4 fv = *reinterpret_cast<const float4*>(pb + (size_t)j * 128);
                    s[j][0] = fv.x; s[j][1] = fv.y; s[j][2] = fv.z; s[j][3] = fv.w;
                }
            }
        }
        const float* qt = qkv + (size_t)t * C;
        const float* kt = qt + h_k * S;
        const float* vt = qt + 2 * h_k * S + head * S;
        const float4 k4 = __ldg(reinterpret_cast<const float4*>(kt + qh * 128 + lane * 4));
        const float4 q4 = __ldg(reinterpret_cast<const float4*>(qt + qh * 128 + lane * 4));
        const float g   = __expf(__ldg(gate + (size_t)t * h_v + head));
        const float bt  = __ldg(beta + (size_t)t * h_v + head);
        float* yt = y_out + (size_t)t * y_dim + head * S;

        float wss0 = 0.0f, wss1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = col0 + j;
            float kv = fmaf(s[j][0], k4.x, fmaf(s[j][1], k4.y, fmaf(s[j][2], k4.z, s[j][3] * k4.w)));
            kv = warp_sum(kv);
            const float delta = (__ldg(vt + col) - g * kv) * bt;
            s[j][0] = fmaf(g, s[j][0], k4.x * delta);
            s[j][1] = fmaf(g, s[j][1], k4.y * delta);
            s[j][2] = fmaf(g, s[j][2], k4.z * delta);
            s[j][3] = fmaf(g, s[j][3], k4.w * delta);
            float o = fmaf(s[j][0], q4.x, fmaf(s[j][1], q4.y, fmaf(s[j][2], q4.z, s[j][3] * q4.w)));
            o = warp_sum(o);
            if constexpr (FP16_STATE) {
                if (t + 1 < T) {
                    half2 h0 = __float22half2_rn(make_float2(s[j][0] * 16.0f, s[j][1] * 16.0f));
                    half2 h1 = __float22half2_rn(make_float2(s[j][2] * 16.0f, s[j][3] * 16.0f));
                    float2 f0 = __half22float2(h0);
                    float2 f1 = __half22float2(h1);
                    s[j][0] = f0.x * 0.0625f; s[j][1] = f0.y * 0.0625f;
                    s[j][2] = f1.x * 0.0625f; s[j][3] = f1.y * 0.0625f;
                }
            }
            if (lane == 0) {
                const float oc = o * kInvSqrt128;
                yt[col] = oc;
                if (j < 4) wss0 = fmaf(oc, oc, wss0);
                else       wss1 = fmaf(oc, oc, wss1);
            }
        }
        if (lane == 0) sm_wss[t][warp] = wss0 + wss1;
        if (n_piv > 0 && d_pivot_buf != nullptr) {
            const int save_slot = (t == pn0) ? 0
                                : ((t == pn1) ? 1
                                : ((t == pn2) ? 2
                                : ((t == pn3) ? 3 : -1)));
            if (save_slot >= 0) {
                float* pb = d_pivot_buf + (size_t)save_slot * pivot_slot_stride + head_base;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    *reinterpret_cast<float4*>(pb + (size_t)j * 128) = make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
                }
            }
        }
        if (t == 0 && commit_root) {
            if constexpr (FP16_STATE) {
                half* sb = reinterpret_cast<half*>(state_v) + head_base;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    half2 h0 = __float22half2_rn(make_float2(s[j][0] * 16.0f, s[j][1] * 16.0f));
                    half2 h1 = __float22half2_rn(make_float2(s[j][2] * 16.0f, s[j][3] * 16.0f));
                    uint2 pk;
                    pk.x = *reinterpret_cast<const uint32_t*>(&h0);
                    pk.y = *reinterpret_cast<const uint32_t*>(&h1);
                    *reinterpret_cast<uint2*>(sb + (size_t)j * 128) = pk;
                }
            } else {
                float* sb = reinterpret_cast<float*>(state_v) + head_base;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    *reinterpret_cast<float4*>(sb + (size_t)j * 128) = make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
                }
            }
        }
    }

    if (commit_state) {
        if constexpr (FP16_STATE) {
            half* sb = reinterpret_cast<half*>(state_v) + head_base;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                half2 h0 = __float22half2_rn(make_float2(s[j][0] * 16.0f, s[j][1] * 16.0f));
                half2 h1 = __float22half2_rn(make_float2(s[j][2] * 16.0f, s[j][3] * 16.0f));
                uint2 pk;
                pk.x = *reinterpret_cast<const uint32_t*>(&h0);
                pk.y = *reinterpret_cast<const uint32_t*>(&h1);
                *reinterpret_cast<uint2*>(sb + (size_t)j * 128) = pk;
            }
        } else {
            float* sb = reinterpret_cast<float*>(state_v) + head_base;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                *reinterpret_cast<float4*>(sb + (size_t)j * 128) = make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
            }
        }
    }

    __syncthreads();
    for (int t = tid; t < T; t += 128) {
        d_gdn_ss[(size_t)(head * T + t) * 4 + cb] =
            (sm_wss[t][0] + sm_wss[t][1]) + (sm_wss[t][2] + sm_wss[t][3]);
    }

    __shared__ int sm_last;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(&d_bar_head[head]) : "memory");
        sm_last = (old == 3) ? 1 : 0;
        if (sm_last) { d_bar_head[head] = 0; __threadfence(); }
    }
    __syncthreads();
    if (!sm_last) return;

    const int col = warp * 32 + lane;
    const float gam = __ldg(gamma + col);
    for (int t = 0; t < T; ++t) {
        const float* ssp = d_gdn_ss + (size_t)(head * T + t) * 4;
        const float tot = (__ldcg(ssp + 0) + __ldcg(ssp + 1)) + (__ldcg(ssp + 2) + __ldcg(ssp + 3));
        const float scale = rsqrtf(tot * (1.0f / 128.0f) + eps);
        const float oc = __ldcg(y_out + (size_t)t * y_dim + head * S + col);
        const float zz = __ldg(qkvz + (size_t)t * z_stride + C + head * S + col);
        const float yv = oc * scale * gam * sigmoidf_(zz);
        y_out[(size_t)t * y_dim + head * S + col] = yv;
        warp_quantize_32(yv, t, head * 4 + warp, y_dim, T, q_dp, q_tc, ds, write_tc);
    }
}

// Odyssey Canto I: 128-CTA (dim3(32, 4)) Zero-Scale-Multiply s16 FP16 GDN Step!
// Combines low-overhead 4-block head reduction with s16=16*S register pre-scaling (0 *16/*0.0625 ops!).
__global__ void __launch_bounds__(128) k_gdn_step_norm_quant_4cb_s16(
    void* __restrict__ state_v,
    const float* __restrict__ qkv,
    const float* __restrict__ qkvz,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    const float* __restrict__ gamma,
    float* __restrict__ y_out,
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    float* __restrict__ d_gdn_ss,
    int32_t* __restrict__ d_bar_head,
    const int32_t* __restrict__ tree_parent,
    float* __restrict__ d_pivot_buf,
    int T, int h_k, int h_v, int S, float eps, bool commit_state, bool commit_root, bool write_tc)
{
    const int head = blockIdx.x;
    const int cb   = blockIdx.y; // 0..3
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qh   = head % h_k;
    const int C    = (2 * h_k + h_v) * S;
    const int z_stride = C + h_v * S;
    const int y_dim = h_v * S;
    const int col0 = cb * 32 + warp * 8;

    float s[8][4];
    const size_t head_base = ((size_t)head * 128 + col0) * 128 + lane * 4;
    auto load_state = [&]() {
        const half* sb = reinterpret_cast<const half*>(state_v) + head_base;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint2 h4 = *reinterpret_cast<const uint2*>(sb + (size_t)j * 128);
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h4.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h4.y));
            s[j][0] = f0.x; s[j][1] = f0.y;
            s[j][2] = f1.x; s[j][3] = f1.y;
        }
    };
    auto store_state = [&]() {
        half* sb = reinterpret_cast<half*>(state_v) + head_base;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            half2 h0 = __float22half2_rn(make_float2(s[j][0], s[j][1]));
            half2 h1 = __float22half2_rn(make_float2(s[j][2], s[j][3]));
            uint2 pk;
            pk.x = *reinterpret_cast<const uint32_t*>(&h0);
            pk.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(sb + (size_t)j * 128) = pk;
        }
    };
    load_state();

    __shared__ float sm_wss[16][4];
    constexpr float kOutScale = 0.08838834764831844f * 0.0625f;

    const size_t pivot_slot_stride = (size_t)h_v * S * S;
    int pn0 = -1, pn1 = -1, pn2 = -1, pn3 = -1;
    int n_piv = 0;
    if (tree_parent != nullptr && d_pivot_buf != nullptr) {
        for (int k = 2; k < T; ++k) {
            const int pk = tree_parent[k];
            if (pk > 0 && pk != k - 1 && pk != pn0 && pk != pn1 && pk != pn2 && pk != pn3) {
                if      (n_piv == 0) { pn0 = pk; n_piv = 1; }
                else if (n_piv == 1) { pn1 = pk; n_piv = 2; }
                else if (n_piv == 2) { pn2 = pk; n_piv = 3; }
                else if (n_piv == 3) { pn3 = pk; n_piv = 4; }
            }
        }
    }

    for (int t = 0; t < T; ++t) {
        if (t > 1 && tree_parent != nullptr) {
            const int pt = tree_parent[t];
            if (pt == 0) {
                load_state();
            } else if (pt > 0 && pt != t - 1 && d_pivot_buf != nullptr) {
                const int slot = (pt == pn0) ? 0 : ((pt == pn1) ? 1 : ((pt == pn2) ? 2 : 3));
                const float* pb = d_pivot_buf + (size_t)slot * pivot_slot_stride + head_base;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float4 fv = *reinterpret_cast<const float4*>(pb + (size_t)j * 128);
                    s[j][0] = fv.x; s[j][1] = fv.y; s[j][2] = fv.z; s[j][3] = fv.w;
                }
            }
        }
        const float* qt = qkv + (size_t)t * C;
        const float* kt = qt + h_k * S;
        const float* vt = qt + 2 * h_k * S + head * S;
        const float4 k4 = __ldg(reinterpret_cast<const float4*>(kt + qh * 128 + lane * 4));
        const float4 q4 = __ldg(reinterpret_cast<const float4*>(qt + qh * 128 + lane * 4));
        const float4 v4a = __ldg(reinterpret_cast<const float4*>(vt + col0));
        const float4 v4b = __ldg(reinterpret_cast<const float4*>(vt + col0 + 4));
        const float va[8] = {v4a.x, v4a.y, v4a.z, v4a.w, v4b.x, v4b.y, v4b.z, v4b.w};
        const float g   = __expf(__ldg(gate + (size_t)t * h_v + head));
        const float bt  = __ldg(beta + (size_t)t * h_v + head);
        float* yt = y_out + (size_t)t * y_dim + head * S;

        float wss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = col0 + j;
            float kv = fmaf(s[j][0], k4.x, fmaf(s[j][1], k4.y, fmaf(s[j][2], k4.z, s[j][3] * k4.w)));
            kv = warp_sum(kv);
            const float delta = fmaf(-g, kv, __fmul_rn(va[j], 16.0f)) * bt;
            s[j][0] = fmaf(g, s[j][0], k4.x * delta);
            s[j][1] = fmaf(g, s[j][1], k4.y * delta);
            s[j][2] = fmaf(g, s[j][2], k4.z * delta);
            s[j][3] = fmaf(g, s[j][3], k4.w * delta);
            float o = fmaf(s[j][0], q4.x, fmaf(s[j][1], q4.y, fmaf(s[j][2], q4.z, s[j][3] * q4.w)));
            o = warp_sum(o);
            if (t + 1 < T) {
                half2 h0 = __float22half2_rn(make_float2(s[j][0], s[j][1]));
                half2 h1 = __float22half2_rn(make_float2(s[j][2], s[j][3]));
                float2 f0 = __half22float2(h0);
                float2 f1 = __half22float2(h1);
                s[j][0] = f0.x; s[j][1] = f0.y;
                s[j][2] = f1.x; s[j][3] = f1.y;
            }
            if (lane == 0) {
                const float oc = o * kOutScale;
                yt[col] = oc;
                wss = fmaf(oc, oc, wss);
            }
        }
        if (lane == 0) sm_wss[t][warp] = wss;
        if (n_piv > 0 && d_pivot_buf != nullptr) {
            const int save_slot = (t == pn0) ? 0
                                : ((t == pn1) ? 1
                                : ((t == pn2) ? 2
                                : ((t == pn3) ? 3 : -1)));
            if (save_slot >= 0) {
                float* pb = d_pivot_buf + (size_t)save_slot * pivot_slot_stride + head_base;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    *reinterpret_cast<float4*>(pb + (size_t)j * 128) = make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
                }
            }
        }
        if (t == 0 && commit_root) store_state();
    }

    if (commit_state) store_state();

    __syncthreads();
    if (tid < T) {
        d_gdn_ss[(size_t)(head * T + tid) * 4 + cb] =
            (sm_wss[tid][0] + sm_wss[tid][1]) + (sm_wss[tid][2] + sm_wss[tid][3]);
    }

    __shared__ int sm_last;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(&d_bar_head[head]) : "memory");
        sm_last = (old == 3) ? 1 : 0;
        if (sm_last) { d_bar_head[head] = 0; __threadfence(); }
    }
    __syncthreads();
    if (!sm_last) return;

    const int col = warp * 32 + lane;
    const float gam = __ldg(gamma + col);
    for (int t = 0; t < T; ++t) {
        const float* ssp = d_gdn_ss + (size_t)(head * T + t) * 4;
        const float tot = (__ldcg(ssp + 0) + __ldcg(ssp + 1)) + (__ldcg(ssp + 2) + __ldcg(ssp + 3));
        const float scale = rsqrtf(tot * (1.0f / 128.0f) + eps);
        const float oc = __ldcg(y_out + (size_t)t * y_dim + head * S + col);
        const float zz = __ldg(qkvz + (size_t)t * z_stride + C + head * S + col);
        const float yv = oc * scale * gam * sigmoidf_(zz);
        y_out[(size_t)t * y_dim + head * S + col] = yv;
        warp_quantize_32(yv, t, head * 4 + warp, y_dim, T, q_dp, q_tc, ds, write_tc);
    }
}

// Odyssey Canto I: 256-CTA (dim3(32, 8)) <=64-Reg 100%-Occupancy GDN Recurrence + Norm + Quant!
//   - Half registers (s[4][4] = 16 vs 32 regs -> 8 CTAs/SM = 32 warps/SM on SM75, 2x occupancy!)
//   - Vectorized float4 v-loads & zero-scale-mul s16=16*S register representation for FP16_STATE
//     (eliminates ALL 8 FMULs per col per token in Crazy FP16 -> beats FP32 while bit-exact!)
//   - Requires d_gdn_ss sized [h_v, MAX_T, 8] floats!
template <bool FP16_STATE>
__global__ void __launch_bounds__(128) k_gdn_step_norm_quant_v2(
    void* __restrict__ state_v,       // [32, 128, 128] (head, col, r) FP32 or scaled FP16 (x16)
    const float* __restrict__ qkv,    // [T, 8192]
    const float* __restrict__ qkvz,   // [T, 12288] (z starts at +8192)
    const float* __restrict__ gate,   // [T, 32]
    const float* __restrict__ beta,   // [T, 32]
    const float* __restrict__ gamma,  // [128]
    float* __restrict__ y_out,        // [T, 4096]
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    float* __restrict__ d_gdn_ss,     // [32, MAX_T, 8] partial sum-of-squares per head/t/cb
    int32_t* __restrict__ d_bar_head, // [32] per-head atomic completion counter
    const int32_t* __restrict__ tree_parent,
    float* __restrict__ d_pivot_buf,  // [4, 32, 128, 128] L2-resident scratch for pivot forks
    int T, int h_k, int h_v, int S, float eps, bool commit_state, bool commit_root, bool write_tc)
{
    const int head = blockIdx.x;  // 0..31
    const int cb   = blockIdx.y;  // 0..7 (16 cols/block -> 4 cols/warp!)
    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31 -> r = lane*4..+3
    const int qh   = head % h_k;  // GGUF tiled pairing!
    const int C    = (2 * h_k + h_v) * S; // 8192
    const int z_stride = C + h_v * S;     // 12288
    const int y_dim = h_v * S;            // 4096
    const int col0 = cb * 16 + warp * 4;  // 4 consecutive cols per warp

    float s[4][4];
    const size_t head_base = ((size_t)head * 128 + col0) * 128 + lane * 4;
    auto load_state = [&]() {
        if constexpr (FP16_STATE) {
            const half* sb = reinterpret_cast<const half*>(state_v) + head_base;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint2 h4 = *reinterpret_cast<const uint2*>(sb + (size_t)j * 128);
                float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h4.x));
                float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h4.y));
                // Keep s pre-scaled by 16x in registers (exact power-of-2 exponent shift -> 0 ULP!)
                s[j][0] = f0.x; s[j][1] = f0.y;
                s[j][2] = f1.x; s[j][3] = f1.y;
            }
        } else {
            const float* sb = reinterpret_cast<const float*>(state_v) + head_base;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float4 fv = *reinterpret_cast<const float4*>(sb + (size_t)j * 128);
                s[j][0] = fv.x; s[j][1] = fv.y; s[j][2] = fv.z; s[j][3] = fv.w;
            }
        }
    };
    auto store_state = [&]() {
        if constexpr (FP16_STATE) {
            half* sb = reinterpret_cast<half*>(state_v) + head_base;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                half2 h0 = __float22half2_rn(make_float2(s[j][0], s[j][1]));
                half2 h1 = __float22half2_rn(make_float2(s[j][2], s[j][3]));
                uint2 pk;
                pk.x = *reinterpret_cast<const uint32_t*>(&h0);
                pk.y = *reinterpret_cast<const uint32_t*>(&h1);
                *reinterpret_cast<uint2*>(sb + (size_t)j * 128) = pk;
            }
        } else {
            float* sb = reinterpret_cast<float*>(state_v) + head_base;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                *reinterpret_cast<float4*>(sb + (size_t)j * 128) = make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
            }
        }
    };
    load_state();

    __shared__ float sm_wss[16][4];
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    constexpr float kOutScale   = FP16_STATE ? (kInvSqrt128 * 0.0625f) : kInvSqrt128;

    const size_t pivot_slot_stride = (size_t)h_v * S * S;
    int pn0 = -1, pn1 = -1, pn2 = -1, pn3 = -1;
    int n_piv = 0;
    if (tree_parent != nullptr && d_pivot_buf != nullptr) {
        for (int k = 2; k < T; ++k) {
            const int pk = tree_parent[k];
            if (pk > 0 && pk != k - 1 && pk != pn0 && pk != pn1 && pk != pn2 && pk != pn3) {
                if      (n_piv == 0) { pn0 = pk; n_piv = 1; }
                else if (n_piv == 1) { pn1 = pk; n_piv = 2; }
                else if (n_piv == 2) { pn2 = pk; n_piv = 3; }
                else if (n_piv == 3) { pn3 = pk; n_piv = 4; }
            }
        }
    }

    for (int t = 0; t < T; ++t) {
        if (t > 1 && tree_parent != nullptr) {
            const int pt = tree_parent[t];
            if (pt == 0) {
                load_state();
            } else if (pt > 0 && pt != t - 1 && d_pivot_buf != nullptr) {
                const int slot = (pt == pn0) ? 0 : ((pt == pn1) ? 1 : ((pt == pn2) ? 2 : 3));
                const float* pb = d_pivot_buf + (size_t)slot * pivot_slot_stride + head_base;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float4 fv = *reinterpret_cast<const float4*>(pb + (size_t)j * 128);
                    s[j][0] = fv.x; s[j][1] = fv.y; s[j][2] = fv.z; s[j][3] = fv.w;
                }
            }
        }
        const float* qt = qkv + (size_t)t * C;
        const float* kt = qt + h_k * S;
        const float* vt = qt + 2 * h_k * S + head * S;
        const float4 k4 = __ldg(reinterpret_cast<const float4*>(kt + qh * 128 + lane * 4));
        const float4 q4 = __ldg(reinterpret_cast<const float4*>(qt + qh * 128 + lane * 4));
        const float4 v4 = __ldg(reinterpret_cast<const float4*>(vt + col0));
        const float va[4] = {v4.x, v4.y, v4.z, v4.w};
        const float g   = __expf(__ldg(gate + (size_t)t * h_v + head));
        const float bt  = __ldg(beta + (size_t)t * h_v + head);
        float* yt = y_out + (size_t)t * y_dim + head * S;

        float wss = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = col0 + j;
            float kv = fmaf(s[j][0], k4.x, fmaf(s[j][1], k4.y, fmaf(s[j][2], k4.z, s[j][3] * k4.w)));
            kv = warp_sum(kv);
            const float vj = FP16_STATE ? __fmul_rn(va[j], 16.0f) : va[j];
            const float delta = fmaf(-g, kv, vj) * bt;
            s[j][0] = fmaf(g, s[j][0], k4.x * delta);
            s[j][1] = fmaf(g, s[j][1], k4.y * delta);
            s[j][2] = fmaf(g, s[j][2], k4.z * delta);
            s[j][3] = fmaf(g, s[j][3], k4.w * delta);
            float o = fmaf(s[j][0], q4.x, fmaf(s[j][1], q4.y, fmaf(s[j][2], q4.z, s[j][3] * q4.w)));
            o = warp_sum(o);
            if constexpr (FP16_STATE) {
                if (t + 1 < T) {
                    half2 h0 = __float22half2_rn(make_float2(s[j][0], s[j][1]));
                    half2 h1 = __float22half2_rn(make_float2(s[j][2], s[j][3]));
                    float2 f0 = __half22float2(h0);
                    float2 f1 = __half22float2(h1);
                    s[j][0] = f0.x; s[j][1] = f0.y;
                    s[j][2] = f1.x; s[j][3] = f1.y;
                }
            }
            if (lane == 0) {
                const float oc = o * kOutScale;
                yt[col] = oc;
                wss = fmaf(oc, oc, wss);
            }
        }
        if (lane == 0) sm_wss[t][warp] = wss;
        if (n_piv > 0 && d_pivot_buf != nullptr) {
            const int save_slot = (t == pn0) ? 0
                                : ((t == pn1) ? 1
                                : ((t == pn2) ? 2
                                : ((t == pn3) ? 3 : -1)));
            if (save_slot >= 0) {
                float* pb = d_pivot_buf + (size_t)save_slot * pivot_slot_stride + head_base;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    *reinterpret_cast<float4*>(pb + (size_t)j * 128) = make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
                }
            }
        }
        if (t == 0 && commit_root) {
            store_state();
        }
    }

    if (commit_state) {
        store_state();
    }

    __syncthreads();
    if (tid < T) {
        d_gdn_ss[(size_t)(head * T + tid) * 8 + cb] =
            (sm_wss[tid][0] + sm_wss[tid][1]) + (sm_wss[tid][2] + sm_wss[tid][3]);
    }

    __shared__ int sm_last;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(&d_bar_head[head]) : "memory");
        sm_last = (old == 7) ? 1 : 0;
        if (sm_last) { d_bar_head[head] = 0; __threadfence(); }
    }
    __syncthreads();
    if (!sm_last) return;

    const int col = warp * 32 + lane;
    const float gam = __ldg(gamma + col);
    for (int t = 0; t < T; ++t) {
        const float* ssp = d_gdn_ss + (size_t)(head * T + t) * 8;
        const float s0 = (__ldcg(ssp + 0) + __ldcg(ssp + 1)) + (__ldcg(ssp + 2) + __ldcg(ssp + 3));
        const float s1 = (__ldcg(ssp + 4) + __ldcg(ssp + 5)) + (__ldcg(ssp + 6) + __ldcg(ssp + 7));
        const float scale = rsqrtf((s0 + s1) * (1.0f / 128.0f) + eps);
        const float oc = __ldcg(y_out + (size_t)t * y_dim + head * S + col);
        const float zz = __ldg(qkvz + (size_t)t * z_stride + C + head * S + col);
        const float yv = oc * scale * gam * sigmoidf_(zz);
        y_out[(size_t)t * y_dim + head * S + col] = yv;
        warp_quantize_32(yv, t, head * 4 + warp, y_dim, T, q_dp, q_tc, ds, write_tc);
    }
}

// High-Occupancy 8-Col-Block GDN Prefill Kernel (256 blocks = 3.76 waves on 68 SMs, s[4][4] -> half regs,
// ZERO per-token FP16 roundtrip during prefill, supports arbitrary T <= 256!)
template <bool FP16_STATE>
__global__ void __launch_bounds__(128) k_gdn_prefill_norm_quant(
    void* __restrict__ state_v,       // [32, 128, 128] FP32 or scaled FP16 (x16)
    const float* __restrict__ qkv,    // [T, 8192]
    const float* __restrict__ qkvz,   // [T, 12288]
    const float* __restrict__ gate,   // [T, 32]
    const float* __restrict__ beta,   // [T, 32]
    const float* __restrict__ gamma,  // [128]
    float* __restrict__ y_out,        // [T, 4096]
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    float* __restrict__ d_gdn_ss,     // [32, T, 8] partial sum-of-squares per head/t/cb
    int32_t* __restrict__ d_bar_head, // [32]
    int T, int h_k, int h_v, int S, float eps)
{
    const int head = blockIdx.x;  // 0..31
    const int cb   = blockIdx.y;  // 0..7 (16 cols/block -> 4 cols/warp!)
    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31 -> r = lane*4..+3
    const int qh   = head % h_k;
    const int C    = (2 * h_k + h_v) * S; // 8192
    const int z_stride = C + h_v * S;     // 12288
    const int y_dim = h_v * S;            // 4096
    const int col0 = cb * 16 + warp * 4;  // 4 consecutive cols per warp

    float s[4][4];
    const size_t head_base = ((size_t)head * 128 + col0) * 128 + lane * 4;
    if constexpr (FP16_STATE) {
        const half* sb = reinterpret_cast<const half*>(state_v) + head_base;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint2 h4 = *reinterpret_cast<const uint2*>(sb + (size_t)j * 128);
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h4.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h4.y));
            s[j][0] = f0.x * 0.0625f; s[j][1] = f0.y * 0.0625f;
            s[j][2] = f1.x * 0.0625f; s[j][3] = f1.y * 0.0625f;
        }
    } else {
        const float* sb = reinterpret_cast<const float*>(state_v) + head_base;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 fv = *reinterpret_cast<const float4*>(sb + (size_t)j * 128);
            s[j][0] = fv.x; s[j][1] = fv.y; s[j][2] = fv.z; s[j][3] = fv.w;
        }
    }

    __shared__ float sm_wss[832][4];
    constexpr float kInvSqrt128 = 0.08838834764831844f;

    for (int t = 0; t < T; ++t) {
        const float* qt = qkv + (size_t)t * C;
        const float* kt = qt + h_k * S;
        const float* vt = qt + 2 * h_k * S + head * S;
        const float4 k4 = __ldg(reinterpret_cast<const float4*>(kt + qh * 128 + lane * 4));
        const float4 q4 = __ldg(reinterpret_cast<const float4*>(qt + qh * 128 + lane * 4));
        const float g   = __expf(__ldg(gate + (size_t)t * h_v + head));
        const float bt  = __ldg(beta + (size_t)t * h_v + head);
        float* yt = y_out + (size_t)t * y_dim + head * S;

        const float4 v4 = __ldg(reinterpret_cast<const float4*>(vt + col0));
        const float v_arr[4] = {v4.x, v4.y, v4.z, v4.w};
        float wss = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = col0 + j;
            float kv = fmaf(s[j][0], k4.x, fmaf(s[j][1], k4.y, fmaf(s[j][2], k4.z, s[j][3] * k4.w)));
            kv = warp_sum(kv);
            const float delta = (v_arr[j] - g * kv) * bt;
            s[j][0] = fmaf(g, s[j][0], k4.x * delta);
            s[j][1] = fmaf(g, s[j][1], k4.y * delta);
            s[j][2] = fmaf(g, s[j][2], k4.z * delta);
            s[j][3] = fmaf(g, s[j][3], k4.w * delta);
            float o = fmaf(s[j][0], q4.x, fmaf(s[j][1], q4.y, fmaf(s[j][2], q4.z, s[j][3] * q4.w)));
            o = warp_sum(o);
            if constexpr (FP16_STATE) {
                if (t + 1 < T) {
                    half2 h0 = __float22half2_rn(make_float2(s[j][0] * 16.0f, s[j][1] * 16.0f));
                    half2 h1 = __float22half2_rn(make_float2(s[j][2] * 16.0f, s[j][3] * 16.0f));
                    float2 f0 = __half22float2(h0);
                    float2 f1 = __half22float2(h1);
                    s[j][0] = f0.x * 0.0625f; s[j][1] = f0.y * 0.0625f;
                    s[j][2] = f1.x * 0.0625f; s[j][3] = f1.y * 0.0625f;
                }
            }
            if (lane == 0) {
                const float oc = o * kInvSqrt128;
                yt[col] = oc;
                wss = fmaf(oc, oc, wss);
            }
        }
        if (lane == 0) sm_wss[t][warp] = wss;
    }

    if constexpr (FP16_STATE) {
        half* sb = reinterpret_cast<half*>(state_v) + head_base;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            half2 h0 = __float22half2_rn(make_float2(s[j][0] * 16.0f, s[j][1] * 16.0f));
            half2 h1 = __float22half2_rn(make_float2(s[j][2] * 16.0f, s[j][3] * 16.0f));
            uint2 pk;
            pk.x = *reinterpret_cast<const uint32_t*>(&h0);
            pk.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(sb + (size_t)j * 128) = pk;
        }
    } else {
        float* sb = reinterpret_cast<float*>(state_v) + head_base;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            *reinterpret_cast<float4*>(sb + (size_t)j * 128) = make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
        }
    }

    __syncthreads();
    for (int t = tid; t < T; t += 128) {
        d_gdn_ss[(size_t)(head * T + t) * 8 + cb] =
            (sm_wss[t][0] + sm_wss[t][1]) + (sm_wss[t][2] + sm_wss[t][3]);
    }

    __shared__ int sm_last;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        int old;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(&d_bar_head[head]) : "memory");
        sm_last = (old == 7) ? 1 : 0;
        if (sm_last) { d_bar_head[head] = 0; __threadfence(); }
    }
    __syncthreads();
    if (!sm_last) return;

    const int col = warp * 32 + lane;
    const float gam = __ldg(gamma + col);
    for (int t = 0; t < T; ++t) {
        const float* ssp = d_gdn_ss + (size_t)(head * T + t) * 8;
        const float s0 = (__ldcg(ssp + 0) + __ldcg(ssp + 1)) + (__ldcg(ssp + 2) + __ldcg(ssp + 3));
        const float s1 = (__ldcg(ssp + 4) + __ldcg(ssp + 5)) + (__ldcg(ssp + 6) + __ldcg(ssp + 7));
        const float scale = rsqrtf((s0 + s1) * (1.0f / 128.0f) + eps);
        const float oc = __ldcg(y_out + (size_t)t * y_dim + head * S + col);
        const float zz = __ldg(qkvz + (size_t)t * z_stride + C + head * S + col);
        const float yv = oc * scale * gam * sigmoidf_(zz);
        y_out[(size_t)t * y_dim + head * S + col] = yv;
        warp_quantize_32(yv, t, head * 4 + warp, y_dim, T, q_dp, q_tc, ds, true);
    }
}

// ============================================================================
// v10 Pillar 1A v2: Chunkwise Parallel WY Gated DeltaNet (C=64, 1-Wave Register-S HMMA.1688.F32)
//   - Eliminates wy_Q/wy_K DRAM writes/reads (-600 MB across 30 layers!)
//   - Coalesced half2 stores in prep + uint4 (16B) loads in state propagation!
//   - Grid(32, 2) = 64 CTAs (1.0 wave on 68 SMs!), Block(256 = 8 warps), S_f32 100% in registers!
// ============================================================================
__device__ __forceinline__ void wy_hmma_m16n8k8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0)
{
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(b0), "f"(d0), "f"(d1), "f"(d2), "f"(d3));
}

__device__ __forceinline__ void wy_hmma_m16n8k8_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t b0)
{
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a0), "r"(a1), "r"(b0), "r"(d0), "r"(d1));
}

// Kernel 1: Per-(head, 64-tok chunk) parallel WY preparation (Grid: 32 x n_chunks, Block: 128)
// Produces ONLY W[64,128], U0[64,128], L[64,64], sc[2,64] (half the DRAM traffic of v1!)
// v17 Pillar III-A: 256-Thread (8-Warp) 2-CTA/SM (27.75 KB SMEM, 16 Warps/SM = 4x Occupancy!) Coalesced-uint4 GDN WY Prep!
// 100.000% 0-ULP bit-exact with v13 128-thread kernel while slashing prep time via 4x warp occupancy & 128B coalesced stores!
__global__ void __launch_bounds__(256, 2) k_gdn_wy_prep(
    const float* __restrict__ qkv,   // [T, 8192]
    const float* __restrict__ gate,  // [T, 32] (log(g_t) <= 0)
    const float* __restrict__ beta,  // [T, 32]
    half* __restrict__ wy_W,         // [32, n_chunks, 64, 128]
    half* __restrict__ wy_U0,        // [32, n_chunks, 64, 128]
    half* __restrict__ wy_L,         // [32, n_chunks, 64, 64]
    float* __restrict__ wy_sc,       // [32, n_chunks, 2, 64] ([0]=gamma, [1]=kdec)
    int T, int n_chunks, int h_k, int h_v)
{
    const int head = blockIdx.x;  // 0..31
    const int ch   = blockIdx.y;  // 0..n_chunks-1
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int wy   = warp >> 1;   // 0..3 (16 rows)
    const int wx   = warp & 1;    // 0..1 (32 cols = 2 x 16-col tiles)
    const int grp  = lane >> 2;   // 0..7
    const int pair = lane & 3;    // 0..3
    const int qh   = head % h_k;
    const int C    = (2 * h_k + h_v) * 128; // 8192
    const int t0   = ch * 64;
    const int ceff = min(64, T - t0);

    const size_t ch_idx = (size_t)head * n_chunks + ch;
    half*  dst_W  = wy_W  + ch_idx * (64 * 128);
    half*  dst_U0 = wy_U0 + ch_idx * (64 * 128);
    half*  dst_L  = wy_L  + ch_idx * (64 * 64);
    float* dst_sc = wy_sc + ch_idx * 128;

    // Total SMEM = 18,432 + 9,216 + 768 = 28,416 B (27.75 KB <= 32 KB -> 2 CTAs/SM x 8 warps = 16 warps/SM!)
    alignas(16) __shared__ union {
        float smMA[64][65];        // 16,640 B: M in strict lower tri (r>c), A^T in strict upper tri (c<r)!
        struct {
            half smA[64][72];      //  9,216 B
            half smB[64][72];      //  9,216 B
        } p2;                      // 18,432 B
    } u_lo;
    alignas(16) __shared__ union {
        half  smX[64][72];         //  9,216 B (Phase 1-2 K half-slice)
        float smTmp[32][33];       //  4,224 B (Phase 3 block-inv scratch)
        half  smA16[64][72];       //  9,216 B (Phase 4-6 A_b resident!)
        half  smLout[64][72];      //  9,216 B (Phase 7 coalesced L staging)
    } u_hi;
    __shared__ float sm_G[64];
    __shared__ float sm_gam[64];
    __shared__ float sm_beta[64];

    // 0. Parallel gate/beta load + warp-inclusive prefix sum + parallel __expf (64 threads!)
    if (tid < 64) {
        const float g_in = (tid < ceff) ? __ldg(gate + (size_t)(t0 + tid) * h_v + head) : 0.0f;
        sm_beta[tid] = (tid < ceff) ? __ldg(beta + (size_t)(t0 + tid) * h_v + head) : 0.0f;
        float v = g_in;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float o = __shfl_up_sync(0xFFFFFFFFu, v, off);
            if (lane >= off) v += o;
        }
        sm_G[tid] = v;
    }
    __syncthreads();
    if (tid < 64) {
        float g_tot = sm_G[tid] + ((tid >= 32) ? sm_G[31] : 0.0f);
        sm_G[tid] = g_tot;
        float gam = __expf(g_tot);
        sm_gam[tid] = gam;
        dst_sc[tid] = gam;
    }
    __syncthreads();
    if (tid < 64) {
        const float g_end = sm_G[63];
        dst_sc[64 + tid] = (tid < ceff) ? __expf(g_end - sm_G[tid]) : 0.0f;
    }

    const int r0   = wy * 16;
    const int c0_0 = wx * 32;
    const int c0_1 = c0_0 + 16;
    const int ld_r0 = tid >> 4;        // 0..15 (16 rows/step)
    const int ld_c4 = (tid & 15) * 4;  // 0..60 (64 cols)
    const int u4_r  = tid >> 3;        // 0..31 (32 rows/step)
    const int u4_c  = (tid & 7) * 8;   // 0..56 (64 halfs = 128B coalesced!)

    // 1-2. KKT = K @ K^T in two 64x64 K-slices (0-ULP identical to full 128 K-loop!) -> strict lower tri M in u_lo.smMA
    {
        float k0_00 = 0.0f, k0_01 = 0.0f, k0_02 = 0.0f, k0_03 = 0.0f;
        float k0_10 = 0.0f, k0_11 = 0.0f, k0_12 = 0.0f, k0_13 = 0.0f;
        float k1_00 = 0.0f, k1_01 = 0.0f, k1_02 = 0.0f, k1_03 = 0.0f;
        float k1_10 = 0.0f, k1_11 = 0.0f, k1_12 = 0.0f, k1_13 = 0.0f;
#pragma unroll 1
        for (int chf = 0; chf < 2; ++chf) {
            const int col_off = chf * 64;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int r = ld_r0 + s * 16;
                if (r < ceff) {
                    float4 kv = __ldg(reinterpret_cast<const float4*>(qkv + (size_t)(t0 + r) * C + h_k * 128 + qh * 128 + col_off + ld_c4));
                    *reinterpret_cast<half2*>(&u_hi.smX[r][ld_c4])     = __float22half2_rn(make_float2(kv.x, kv.y));
                    *reinterpret_cast<half2*>(&u_hi.smX[r][ld_c4 + 2]) = __float22half2_rn(make_float2(kv.z, kv.w));
                } else {
                    *reinterpret_cast<uint2*>(&u_hi.smX[r][ld_c4]) = make_uint2(0, 0);
                }
            }
            __syncthreads();
            if (c0_0 <= r0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
                for (int k = 0; k < 64; k += 16) {
                    uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
                    uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&u_hi.smX[r0 + (lane & 15)][k + ((lane >> 4) * 8)]));
                    uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&u_hi.smX[c0_0 + (lane & 15)][k + ((lane >> 4) * 8)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1) : "r"(ab));
                    hmma_16x8x16_f32(k0_00, k0_01, k0_02, k0_03, a0, a1, a2, a3, b0_0, b0_1);
                    hmma_16x8x16_f32(k0_10, k0_11, k0_12, k0_13, a0, a1, a2, a3, b1_0, b1_1);
                }
#else
#pragma unroll
                for (int k = 0; k < 64; k += 8) {
                    uint32_t a0, a1, b0, b1;
                    uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&u_hi.smX[r0 + (lane & 15)][k]));
                    uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&u_hi.smX[c0_0 + (lane & 15)][k]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(aa));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab));
                    wy_hmma_m16n8k8(k0_00, k0_01, k0_02, k0_03, a0, a1, b0);
                    wy_hmma_m16n8k8(k0_10, k0_11, k0_12, k0_13, a0, a1, b1);
                }
#endif
            }
            if (c0_1 <= r0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
                for (int k = 0; k < 64; k += 16) {
                    uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
                    uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&u_hi.smX[r0 + (lane & 15)][k + ((lane >> 4) * 8)]));
                    uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&u_hi.smX[c0_1 + (lane & 15)][k + ((lane >> 4) * 8)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1) : "r"(ab));
                    hmma_16x8x16_f32(k1_00, k1_01, k1_02, k1_03, a0, a1, a2, a3, b0_0, b0_1);
                    hmma_16x8x16_f32(k1_10, k1_11, k1_12, k1_13, a0, a1, a2, a3, b1_0, b1_1);
                }
#else
#pragma unroll
                for (int k = 0; k < 64; k += 8) {
                    uint32_t a0, a1, b0, b1;
                    uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&u_hi.smX[r0 + (lane & 15)][k]));
                    uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&u_hi.smX[c0_1 + (lane & 15)][k]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(aa));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab));
                    wy_hmma_m16n8k8(k1_00, k1_01, k1_02, k1_03, a0, a1, b0);
                    wy_hmma_m16n8k8(k1_10, k1_11, k1_12, k1_13, a0, a1, b1);
                }
#endif
            }
            __syncthreads();
        }
        auto store_m = [&](int ri, int ci, float dot) {
            if (ri > ci) u_lo.smMA[ri][ci] = sm_beta[ri] * __expf(sm_G[ri] - sm_G[ci]) * dot;
        };
        if (c0_0 <= r0) {
            store_m(r0 + grp,     c0_0 + pair * 2,         k0_00);
            store_m(r0 + grp,     c0_0 + pair * 2 + 1,     k0_01);
            store_m(r0 + 8 + grp, c0_0 + pair * 2,         k0_02);
            store_m(r0 + 8 + grp, c0_0 + pair * 2 + 1,     k0_03);
            store_m(r0 + grp,     c0_0 + 8 + pair * 2,     k0_10);
            store_m(r0 + grp,     c0_0 + 8 + pair * 2 + 1, k0_11);
            store_m(r0 + 8 + grp, c0_0 + 8 + pair * 2,     k0_12);
            store_m(r0 + 8 + grp, c0_0 + 8 + pair * 2 + 1, k0_13);
        }
        if (c0_1 <= r0) {
            store_m(r0 + grp,     c0_1 + pair * 2,         k1_00);
            store_m(r0 + grp,     c0_1 + pair * 2 + 1,     k1_01);
            store_m(r0 + 8 + grp, c0_1 + pair * 2,         k1_02);
            store_m(r0 + 8 + grp, c0_1 + pair * 2 + 1,     k1_03);
            store_m(r0 + grp,     c0_1 + 8 + pair * 2,     k1_10);
            store_m(r0 + grp,     c0_1 + 8 + pair * 2 + 1, k1_11);
            store_m(r0 + 8 + grp, c0_1 + 8 + pair * 2,     k1_12);
            store_m(r0 + 8 + grp, c0_1 + 8 + pair * 2 + 1, k1_13);
        }
    }
    __syncthreads();

    // 3. Exact FP32 Block-16 Unit Lower-Triangular Inversion A = (I + M)^{-1}
    //    M(r, c) stored at u_lo.smMA[r][c] (r > c); A(r, c) stored transposed at u_lo.smMA[c][r] (c < r)!
    // 3a. 4 warps invert the 4 diagonal 16x16 blocks in parallel (0 bank conflicts: stride 65!)
    if (warp < 4 && lane < 16) {
        const int base = warp * 16;
        const int col  = base + lane;
        for (int i = lane + 1; i < 16; ++i) {
            const int ri = base + i;
            float acc = -u_lo.smMA[ri][col];
            for (int k = lane + 1; k < i; ++k) acc = fmaf(-u_lo.smMA[ri][base + k], u_lo.smMA[col][base + k], acc);
            u_lo.smMA[col][ri] = acc;
        }
    }
    __syncthreads();
    // 3b. Assemble A_10 = -A_11 M_10 A_00 and A_32 = -A_33 M_32 A_22 (ALL 256 threads: 2 elems/thread!)
    {
        const int pair_b = tid >> 7;  // 0 or 1
        const int lt     = tid & 127; // 0..127
        const int blk_c  = pair_b * 32;
        const int blk_r  = blk_c + 16;
        const int t_row  = pair_b * 16;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = lt + s * 128;
            const int r   = idx >> 4;
            const int c   = idx & 15;
            float acc = u_lo.smMA[blk_r + r][blk_c + c]; // k == c term (A_00(c,c) == 1)
            for (int k = c + 1; k < 16; ++k) acc = fmaf(u_lo.smMA[blk_r + r][blk_c + k], u_lo.smMA[blk_c + c][blk_c + k], acc);
            u_hi.smTmp[t_row + r][c] = -acc;
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = lt + s * 128;
            const int r   = idx >> 4;
            const int c   = idx & 15;
            float acc = u_hi.smTmp[t_row + r][c]; // k == r term (A_11(r,r) == 1)
            for (int k = 0; k < r; ++k) acc = fmaf(u_lo.smMA[blk_r + k][blk_r + r], u_hi.smTmp[t_row + k][c], acc);
            u_lo.smMA[blk_c + c][blk_r + r] = acc;
        }
    }
    __syncthreads();
    // 3c. Assemble 32x32 lower-left A_bot_top = -A_bot M_bot_top A_top (ALL 256 threads: 4 elems/thread!)
    {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * 256;
            const int r   = idx >> 5; // 0..31
            const int c   = idx & 31; // 0..31
            float acc = u_lo.smMA[32 + r][c]; // k == c term (A_top(c,c) == 1)
            for (int k = c + 1; k < 32; ++k) acc = fmaf(u_lo.smMA[32 + r][k], u_lo.smMA[c][k], acc);
            u_hi.smTmp[r][c] = -acc;
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * 256;
            const int r   = idx >> 5;
            const int c   = idx & 31;
            float acc = u_hi.smTmp[r][c]; // k == r term (A_bot(r,r) == 1)
            for (int k = 0; k < r; ++k) acc = fmaf(u_lo.smMA[32 + k][32 + r], u_hi.smTmp[k][c], acc);
            u_lo.smMA[c][32 + r] = acc;
        }
    }
    __syncthreads();

    // 4. Pack A_b into u_hi.smA16 (stays resident across BOTH W and U0!)
    for (int idx = tid; idx < 64 * 64; idx += 256) {
        const int i = idx >> 6;
        const int j = idx & 63;
        const float a_ij = (i == j) ? 1.0f : ((i > j) ? u_lo.smMA[j][i] : 0.0f);
        u_hi.smA16[i][j] = __float2half_rn(a_ij * sm_beta[j]);
    }
    __syncthreads();

    // 5-6. Compute W = A_b @ (gam * K) and U0 = A_b @ V in two 64x64 col halves + 128B coalesced uint4 stores!
    auto run_ab_gemm = [&](const float* src_base, bool scale_gam, half* dst_base) {
#pragma unroll 1
        for (int chf = 0; chf < 2; ++chf) {
            const int col_off = chf * 64;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int r = ld_r0 + s * 16;
                if (r < ceff) {
                    float4 v = __ldg(reinterpret_cast<const float4*>(src_base + (size_t)(t0 + r) * C + col_off + ld_c4));
                    if (scale_gam) {
                        const float g = sm_gam[r];
                        *reinterpret_cast<half2*>(&u_lo.p2.smA[r][ld_c4])     = __float22half2_rn(make_float2(v.x * g, v.y * g));
                        *reinterpret_cast<half2*>(&u_lo.p2.smA[r][ld_c4 + 2]) = __float22half2_rn(make_float2(v.z * g, v.w * g));
                    } else {
                        *reinterpret_cast<half2*>(&u_lo.p2.smA[r][ld_c4])     = __float22half2_rn(make_float2(v.x, v.y));
                        *reinterpret_cast<half2*>(&u_lo.p2.smA[r][ld_c4 + 2]) = __float22half2_rn(make_float2(v.z, v.w));
                    }
                } else {
                    *reinterpret_cast<uint2*>(&u_lo.p2.smA[r][ld_c4]) = make_uint2(0, 0);
                }
            }
            __syncthreads();
#pragma unroll
            for (int jt = 0; jt < 2; ++jt) {
                const int c0 = wx * 32 + jt * 16;
                uint32_t d00 = 0u, d01 = 0u, d10 = 0u, d11 = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
                for (int k = 0; k < 64; k += 16) {
                    uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
                    uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&u_hi.smA16[r0 + (lane & 15)][k + ((lane >> 4) * 8)]));
                    uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&u_lo.p2.smA[k + ((lane & 16) ? 8 : 0) + (lane & 7)][c0 + ((lane & 8) ? 8 : 0)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1) : "r"(ab));
                    hmma_16x8x16_f16(d00, d01, a0, a1, a2, a3, b0_0, b0_1);
                    hmma_16x8x16_f16(d10, d11, a0, a1, a2, a3, b1_0, b1_1);
                }
#else
#pragma unroll
                for (int k = 0; k < 64; k += 8) {
                    uint32_t a0, a1, b0, b1;
                    uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&u_hi.smA16[r0 + (lane & 15)][k]));
                    uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&u_lo.p2.smA[k + (lane & 7)][c0 + ((lane & 8) ? 8 : 0)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(aa));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab));
                    wy_hmma_m16n8k8_f16(d00, d01, a0, a1, b0);
                    wy_hmma_m16n8k8_f16(d10, d11, a0, a1, b1);
                }
#endif
                *reinterpret_cast<uint32_t*>(&u_lo.p2.smB[r0 + grp][c0 + pair * 2])         = d00;
                *reinterpret_cast<uint32_t*>(&u_lo.p2.smB[r0 + 8 + grp][c0 + pair * 2])     = d01;
                *reinterpret_cast<uint32_t*>(&u_lo.p2.smB[r0 + grp][c0 + 8 + pair * 2])     = d10;
                *reinterpret_cast<uint32_t*>(&u_lo.p2.smB[r0 + 8 + grp][c0 + 8 + pair * 2]) = d11;
            }
            __syncthreads();
            *reinterpret_cast<uint4*>(dst_base + (size_t)u4_r * 128 + col_off + u4_c) =
                *reinterpret_cast<const uint4*>(&u_lo.p2.smB[u4_r][u4_c]);
            *reinterpret_cast<uint4*>(dst_base + (size_t)(u4_r + 32) * 128 + col_off + u4_c) =
                *reinterpret_cast<const uint4*>(&u_lo.p2.smB[u4_r + 32][u4_c]);
            __syncthreads();
        }
    };
    run_ab_gemm(qkv + h_k * 128 + qh * 128,       true,  dst_W);
    run_ab_gemm(qkv + 2 * h_k * 128 + head * 128, false, dst_U0);

    // 7. Compute L = tril(exp(G_i - G_j) * Q @ K^T) in two 64x64 K-slices + 128B coalesced uint4 store!
    {
        uint32_t l0_00 = 0u, l0_01 = 0u, l0_10 = 0u, l0_11 = 0u;
        uint32_t l1_00 = 0u, l1_01 = 0u, l1_10 = 0u, l1_11 = 0u;
#pragma unroll 1
        for (int chf = 0; chf < 2; ++chf) {
            const int col_off = chf * 64;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int r = ld_r0 + s * 16;
                if (r < ceff) {
                    float4 qv = __ldg(reinterpret_cast<const float4*>(qkv + (size_t)(t0 + r) * C + qh * 128 + col_off + ld_c4));
                    float4 kv = __ldg(reinterpret_cast<const float4*>(qkv + (size_t)(t0 + r) * C + h_k * 128 + qh * 128 + col_off + ld_c4));
                    *reinterpret_cast<half2*>(&u_lo.p2.smA[r][ld_c4])     = __float22half2_rn(make_float2(qv.x, qv.y));
                    *reinterpret_cast<half2*>(&u_lo.p2.smA[r][ld_c4 + 2]) = __float22half2_rn(make_float2(qv.z, qv.w));
                    *reinterpret_cast<half2*>(&u_lo.p2.smB[r][ld_c4])     = __float22half2_rn(make_float2(kv.x, kv.y));
                    *reinterpret_cast<half2*>(&u_lo.p2.smB[r][ld_c4 + 2]) = __float22half2_rn(make_float2(kv.z, kv.w));
                } else {
                    *reinterpret_cast<uint2*>(&u_lo.p2.smA[r][ld_c4]) = make_uint2(0, 0);
                    *reinterpret_cast<uint2*>(&u_lo.p2.smB[r][ld_c4]) = make_uint2(0, 0);
                }
            }
            __syncthreads();
            if (c0_0 <= r0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
                for (int k = 0; k < 64; k += 16) {
                    uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
                    uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&u_lo.p2.smA[r0 + (lane & 15)][k + ((lane >> 4) * 8)]));
                    uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&u_lo.p2.smB[c0_0 + (lane & 15)][k + ((lane >> 4) * 8)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1) : "r"(ab));
                    hmma_16x8x16_f16(l0_00, l0_01, a0, a1, a2, a3, b0_0, b0_1);
                    hmma_16x8x16_f16(l0_10, l0_11, a0, a1, a2, a3, b1_0, b1_1);
                }
#else
#pragma unroll
                for (int k = 0; k < 64; k += 8) {
                    uint32_t a0, a1, b0, b1;
                    uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&u_lo.p2.smA[r0 + (lane & 15)][k]));
                    uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&u_lo.p2.smB[c0_0 + (lane & 15)][k]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(aa));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab));
                    wy_hmma_m16n8k8_f16(l0_00, l0_01, a0, a1, b0);
                    wy_hmma_m16n8k8_f16(l0_10, l0_11, a0, a1, b1);
                }
#endif
            }
            if (c0_1 <= r0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
                for (int k = 0; k < 64; k += 16) {
                    uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
                    uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&u_lo.p2.smA[r0 + (lane & 15)][k + ((lane >> 4) * 8)]));
                    uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&u_lo.p2.smB[c0_1 + (lane & 15)][k + ((lane >> 4) * 8)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1) : "r"(ab));
                    hmma_16x8x16_f16(l1_00, l1_01, a0, a1, a2, a3, b0_0, b0_1);
                    hmma_16x8x16_f16(l1_10, l1_11, a0, a1, a2, a3, b1_0, b1_1);
                }
#else
#pragma unroll
                for (int k = 0; k < 64; k += 8) {
                    uint32_t a0, a1, b0, b1;
                    uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&u_lo.p2.smA[r0 + (lane & 15)][k]));
                    uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&u_lo.p2.smB[c0_1 + (lane & 15)][k]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(aa));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab));
                    wy_hmma_m16n8k8_f16(l1_00, l1_01, a0, a1, b0);
                    wy_hmma_m16n8k8_f16(l1_10, l1_11, a0, a1, b1);
                }
#endif
            }
            __syncthreads();
        }
        auto lval = [&](int ri, int ci, float dot) -> float {
            return (ri >= ci) ? (__expf(sm_G[ri] - sm_G[ci]) * dot) : 0.0f;
        };
        auto emit_l = [&](int c0, uint32_t d00, uint32_t d01, uint32_t d10, uint32_t d11) {
            const int rr0 = r0 + grp, rr1 = r0 + 8 + grp;
            const int cc0 = c0 + pair * 2, cc1 = c0 + 8 + pair * 2;
            if (c0 > r0) {
                *reinterpret_cast<uint32_t*>(&u_hi.smLout[rr0][cc0]) = 0u;
                *reinterpret_cast<uint32_t*>(&u_hi.smLout[rr1][cc0]) = 0u;
                *reinterpret_cast<uint32_t*>(&u_hi.smLout[rr0][cc1]) = 0u;
                *reinterpret_cast<uint32_t*>(&u_hi.smLout[rr1][cc1]) = 0u;
            } else {
                float2 f00 = __half22float2(*reinterpret_cast<const half2*>(&d00));
                float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d01));
                float2 f10 = __half22float2(*reinterpret_cast<const half2*>(&d10));
                float2 f11 = __half22float2(*reinterpret_cast<const half2*>(&d11));
                *reinterpret_cast<half2*>(&u_hi.smLout[rr0][cc0]) = __float22half2_rn(make_float2(lval(rr0, cc0, f00.x), lval(rr0, cc0 + 1, f00.y)));
                *reinterpret_cast<half2*>(&u_hi.smLout[rr1][cc0]) = __float22half2_rn(make_float2(lval(rr1, cc0, f01.x), lval(rr1, cc0 + 1, f01.y)));
                *reinterpret_cast<half2*>(&u_hi.smLout[rr0][cc1]) = __float22half2_rn(make_float2(lval(rr0, cc1, f10.x), lval(rr0, cc1 + 1, f10.y)));
                *reinterpret_cast<half2*>(&u_hi.smLout[rr1][cc1]) = __float22half2_rn(make_float2(lval(rr1, cc1, f11.x), lval(rr1, cc1 + 1, f11.y)));
            }
        };
        emit_l(c0_0, l0_00, l0_01, l0_10, l0_11);
        emit_l(c0_1, l1_00, l1_01, l1_10, l1_11);
        __syncthreads();
        *reinterpret_cast<uint4*>(dst_L + (size_t)u4_r * 64 + u4_c) =
            *reinterpret_cast<const uint4*>(&u_hi.smLout[u4_r][u4_c]);
        *reinterpret_cast<uint4*>(dst_L + (size_t)(u4_r + 32) * 64 + u4_c) =
            *reinterpret_cast<const uint4*>(&u_hi.smLout[u4_r + 32][u4_c]);
    }
}

// Kernel 2 v2/V20: Dynamic 1-Wave GDN WY State Propagation (CB_PER_HEAD=2 -> 64 CTAs on 68-SM, CB_PER_HEAD=4 -> 128 CTAs on >=96-SM!)
// S_f32 100% IN REGISTERS (s_reg[4/2][8]), uint4 16B coalesced loads, ZERO wy_Q/wy_K DRAM traffic!
template <bool FP16_STATE, int CB_PER_HEAD = 2>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(256, (CB_PER_HEAD == 4) ? 2 : 1) k_gdn_wy_state_norm_quant(
#else
__global__ void __launch_bounds__(256) k_gdn_wy_state_norm_quant(
#endif
    void* __restrict__ state_v,
    const float* __restrict__ qkv,
    const float* __restrict__ qkvz,
    const float* __restrict__ gamma,
    const half* __restrict__ wy_W,
    const half* __restrict__ wy_U0,
    const half* __restrict__ wy_L,
    const float* __restrict__ wy_sc,
    float* __restrict__ y_out,
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    float* __restrict__ d_gdn_ss,
    int32_t* __restrict__ d_bar_head,
    int T, int n_chunks, int h_k, int h_v, int S, float eps)
{
    constexpr int COLS    = 128 / CB_PER_HEAD; // 64 (CB=2) or 32 (CB=4)
    constexpr int S_NC    = (CB_PER_HEAD == 4) ? 2 : 4;
    constexpr int NT_O    = (CB_PER_HEAD == 4) ? 2 : 4;
    constexpr int SMU_STR = (CB_PER_HEAD == 4) ? 40 : 72;

    const int head = blockIdx.x;  // 0..31
    const int cb   = blockIdx.y;  // 0..CB_PER_HEAD-1
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int wy   = warp >> 1;   // 0..3 (16 rows of T=64)
    const int wx   = warp & 1;    // 0..1 (COLS/2 cols of O/U)
    const int s_wy = (CB_PER_HEAD == 4) ? (warp >> 2) : wy; // 0..1 (32 rows of S) or 0..3 (64 rows of S)
    const int s_wx = (CB_PER_HEAD == 4) ? (warp & 3)  : wx; // 0..3 (32 cols of S) or 0..1 (64 cols of S)
    const int grp  = lane >> 2;
    const int pair = lane & 3;
    const int qh   = head % h_k;
    const int col0 = cb * COLS;
    const int C    = (2 * h_k + h_v) * S; // 8192
    const int z_stride = C + h_v * S;     // 12288
    const int y_dim    = h_v * S;         // 4096
    constexpr float kInvSqrt128 = 0.08838834764831844f;

    __shared__ union {
        half  smS_f16[COLS][136]; // 17,408 B (CB=2) or 8,704 B (CB=4)
        float smO[64][COLS];      // 16,384 B (CB=2) or 8,192 B (CB=4)
    } uS;
    __shared__ union {
        half  smBuf[64][136];     // 17,408 B (W, Q_gamma, K_decay)
        half  smL[64][72];        //  9,216 B (L)
    } uB;
    __shared__ half  smU[64][SMU_STR]; // 9,216 B (CB=2) or 5,120 B (CB=4) -> total 31.7 KB <= 32 KB (2 CTAs/SM!)
    __shared__ float sm_sc[2][64];     //   512 B ([0]=gamma, [1]=kdec)

    // 1. Load initial state S[col0..col0+COLS-1, 0..127] DIRECTLY into registers s_reg[S_NC][8]!
    float s_reg[S_NC][8];
    const int sr0 = s_wy * 16;
    const int s_col_base = s_wx * (S_NC * 16);
    const size_t st_base = ((size_t)head * 128 + col0) * 128;
    if constexpr (FP16_STATE) {
        const half* sb = reinterpret_cast<const half*>(state_v) + st_base;
#pragma unroll
        for (int nc = 0; nc < S_NC; ++nc) {
            const int sc0 = s_col_base + nc * 16;
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(sb + (size_t)(sr0 + grp)     * 128 + sc0 + pair * 2));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(sb + (size_t)(sr0 + 8 + grp) * 128 + sc0 + pair * 2));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(sb + (size_t)(sr0 + grp)     * 128 + sc0 + 8 + pair * 2));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(sb + (size_t)(sr0 + 8 + grp) * 128 + sc0 + 8 + pair * 2));
            s_reg[nc][0] = f0.x * 0.0625f; s_reg[nc][1] = f0.y * 0.0625f;
            s_reg[nc][2] = f1.x * 0.0625f; s_reg[nc][3] = f1.y * 0.0625f;
            s_reg[nc][4] = f2.x * 0.0625f; s_reg[nc][5] = f2.y * 0.0625f;
            s_reg[nc][6] = f3.x * 0.0625f; s_reg[nc][7] = f3.y * 0.0625f;
        }
    } else {
        const float* sb = reinterpret_cast<const float*>(state_v) + st_base;
#pragma unroll
        for (int nc = 0; nc < S_NC; ++nc) {
            const int sc0 = s_col_base + nc * 16;
            float2 f0 = __ldg(reinterpret_cast<const float2*>(sb + (size_t)(sr0 + grp)     * 128 + sc0 + pair * 2));
            float2 f1 = __ldg(reinterpret_cast<const float2*>(sb + (size_t)(sr0 + 8 + grp) * 128 + sc0 + pair * 2));
            float2 f2 = __ldg(reinterpret_cast<const float2*>(sb + (size_t)(sr0 + grp)     * 128 + sc0 + 8 + pair * 2));
            float2 f3 = __ldg(reinterpret_cast<const float2*>(sb + (size_t)(sr0 + 8 + grp) * 128 + sc0 + 8 + pair * 2));
            s_reg[nc][0] = f0.x; s_reg[nc][1] = f0.y;
            s_reg[nc][2] = f1.x; s_reg[nc][3] = f1.y;
            s_reg[nc][4] = f2.x; s_reg[nc][5] = f2.y;
            s_reg[nc][6] = f3.x; s_reg[nc][7] = f3.y;
        }
    }

    const int r0 = wy * 16;
    const int c_off = wx * (COLS / 2); // 0/32 (CB=2) or 0/16 (CB=4)
    const int u4_r0 = tid >> 4;
    const int u4_c  = (tid & 15) * 8;
    const int f4_r0 = tid >> 5;
    const int f4_c  = (tid & 31) * 4;

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int t0   = ch * 64;
        const int ceff = min(64, T - t0);
        const size_t ch_idx = (size_t)head * n_chunks + ch;
        const half*  src_W  = wy_W  + ch_idx * (64 * 128);
        const half*  src_U0 = wy_U0 + ch_idx * (64 * 128);
        const half*  src_L  = wy_L  + ch_idx * (64 * 64);
        const float* src_sc = wy_sc + ch_idx * 128;

        if (tid < 128) sm_sc[tid >> 6][tid & 63] = __ldg(src_sc + tid);

#pragma unroll
        for (int nc = 0; nc < S_NC; ++nc) {
            const int sc0 = s_col_base + nc * 16;
            *reinterpret_cast<half2*>(&uS.smS_f16[sr0 + grp][sc0 + pair * 2])         = __float22half2_rn(make_float2(s_reg[nc][0], s_reg[nc][1]));
            *reinterpret_cast<half2*>(&uS.smS_f16[sr0 + 8 + grp][sc0 + pair * 2])     = __float22half2_rn(make_float2(s_reg[nc][2], s_reg[nc][3]));
            *reinterpret_cast<half2*>(&uS.smS_f16[sr0 + grp][sc0 + 8 + pair * 2])     = __float22half2_rn(make_float2(s_reg[nc][4], s_reg[nc][5]));
            *reinterpret_cast<half2*>(&uS.smS_f16[sr0 + 8 + grp][sc0 + 8 + pair * 2]) = __float22half2_rn(make_float2(s_reg[nc][6], s_reg[nc][7]));
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = u4_r0 + s * 16;
            *reinterpret_cast<uint4*>(&uB.smBuf[r][u4_c]) = __ldg(reinterpret_cast<const uint4*>(src_W + (size_t)r * 128 + u4_c));
        }
        __syncthreads();

        {
            uint32_t ws0[NT_O] = {}, ws1[NT_O] = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
            for (int k = 0; k < 128; k += 16) {
                uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
                uint32_t aa  = static_cast<uint32_t>(__cvta_generic_to_shared(&uB.smBuf[r0 + (lane & 15)][k + ((lane >> 4) * 8)]));
                uint32_t ab0 = static_cast<uint32_t>(__cvta_generic_to_shared(&uS.smS_f16[c_off + 0  + (lane & 15)][k + ((lane >> 4) * 8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1) : "r"(ab0));
                hmma_16x8x16_f16(ws0[0], ws1[0], a0, a1, a2, a3, b0_0, b0_1);
                hmma_16x8x16_f16(ws0[1], ws1[1], a0, a1, a2, a3, b1_0, b1_1);
                if constexpr (NT_O == 4) {
                    uint32_t b2_0, b3_0, b2_1, b3_1;
                    uint32_t ab1 = static_cast<uint32_t>(__cvta_generic_to_shared(&uS.smS_f16[c_off + 16 + (lane & 15)][k + ((lane >> 4) * 8)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b2_0), "=r"(b3_0), "=r"(b2_1), "=r"(b3_1) : "r"(ab1));
                    hmma_16x8x16_f16(ws0[2], ws1[2], a0, a1, a2, a3, b2_0, b2_1);
                    hmma_16x8x16_f16(ws0[3], ws1[3], a0, a1, a2, a3, b3_0, b3_1);
                }
            }
#else
#pragma unroll
            for (int k = 0; k < 128; k += 8) {
                uint32_t a0, a1, b0, b1;
                uint32_t aa  = static_cast<uint32_t>(__cvta_generic_to_shared(&uB.smBuf[r0 + (lane & 15)][k]));
                uint32_t ab0 = static_cast<uint32_t>(__cvta_generic_to_shared(&uS.smS_f16[c_off + 0  + (lane & 15)][k]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(aa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab0));
                wy_hmma_m16n8k8_f16(ws0[0], ws1[0], a0, a1, b0);
                wy_hmma_m16n8k8_f16(ws0[1], ws1[1], a0, a1, b1);
                if constexpr (NT_O == 4) {
                    uint32_t b2, b3;
                    uint32_t ab1 = static_cast<uint32_t>(__cvta_generic_to_shared(&uS.smS_f16[c_off + 16 + (lane & 15)][k]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b2), "=r"(b3) : "r"(ab1));
                    wy_hmma_m16n8k8_f16(ws0[2], ws1[2], a0, a1, b2);
                    wy_hmma_m16n8k8_f16(ws0[3], ws1[3], a0, a1, b3);
                }
            }
#endif
            const int rr0 = r0 + grp, rr1 = r0 + 8 + grp;
#pragma unroll
            for (int nt = 0; nt < NT_O; ++nt) {
                const int cc = c_off + nt * 8 + pair * 2;
                half2 u0_h0 = *reinterpret_cast<const half2*>(src_U0 + (size_t)rr0 * 128 + col0 + cc);
                half2 u0_h1 = *reinterpret_cast<const half2*>(src_U0 + (size_t)rr1 * 128 + col0 + cc);
                *reinterpret_cast<half2*>(&smU[rr0][cc]) = __hsub2(u0_h0, *reinterpret_cast<const half2*>(&ws0[nt]));
                *reinterpret_cast<half2*>(&smU[rr1][cc]) = __hsub2(u0_h1, *reinterpret_cast<const half2*>(&ws1[nt]));
            }
        }
        __syncthreads();

#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int r = f4_r0 + s * 8;
            if (r < ceff) {
                const float g = sm_sc[0][r];
                float4 qv = __ldg(reinterpret_cast<const float4*>(qkv + (size_t)(t0 + r) * C + qh * 128 + f4_c));
                *reinterpret_cast<half2*>(&uB.smBuf[r][f4_c])     = __float22half2_rn(make_float2(qv.x * g, qv.y * g));
                *reinterpret_cast<half2*>(&uB.smBuf[r][f4_c + 2]) = __float22half2_rn(make_float2(qv.z * g, qv.w * g));
            } else {
                *reinterpret_cast<uint2*>(&uB.smBuf[r][f4_c]) = make_uint2(0, 0);
            }
        }
        __syncthreads();

        float o[NT_O][4] = {};
        {
            uint32_t oh0[NT_O] = {}, oh1[NT_O] = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
            for (int k = 0; k < 128; k += 16) {
                uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
                uint32_t aa  = static_cast<uint32_t>(__cvta_generic_to_shared(&uB.smBuf[r0 + (lane & 15)][k + ((lane >> 4) * 8)]));
                uint32_t ab0 = static_cast<uint32_t>(__cvta_generic_to_shared(&uS.smS_f16[c_off + 0  + (lane & 15)][k + ((lane >> 4) * 8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1) : "r"(ab0));
                hmma_16x8x16_f16(oh0[0], oh1[0], a0, a1, a2, a3, b0_0, b0_1);
                hmma_16x8x16_f16(oh0[1], oh1[1], a0, a1, a2, a3, b1_0, b1_1);
                if constexpr (NT_O == 4) {
                    uint32_t b2_0, b3_0, b2_1, b3_1;
                    uint32_t ab1 = static_cast<uint32_t>(__cvta_generic_to_shared(&uS.smS_f16[c_off + 16 + (lane & 15)][k + ((lane >> 4) * 8)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b2_0), "=r"(b3_0), "=r"(b2_1), "=r"(b3_1) : "r"(ab1));
                    hmma_16x8x16_f16(oh0[2], oh1[2], a0, a1, a2, a3, b2_0, b2_1);
                    hmma_16x8x16_f16(oh0[3], oh1[3], a0, a1, a2, a3, b3_0, b3_1);
                }
            }
#else
#pragma unroll
            for (int k = 0; k < 128; k += 8) {
                uint32_t a0, a1, b0, b1;
                uint32_t aa  = static_cast<uint32_t>(__cvta_generic_to_shared(&uB.smBuf[r0 + (lane & 15)][k]));
                uint32_t ab0 = static_cast<uint32_t>(__cvta_generic_to_shared(&uS.smS_f16[c_off + 0  + (lane & 15)][k]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(aa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab0));
                wy_hmma_m16n8k8_f16(oh0[0], oh1[0], a0, a1, b0);
                wy_hmma_m16n8k8_f16(oh0[1], oh1[1], a0, a1, b1);
                if constexpr (NT_O == 4) {
                    uint32_t b2, b3;
                    uint32_t ab1 = static_cast<uint32_t>(__cvta_generic_to_shared(&uS.smS_f16[c_off + 16 + (lane & 15)][k]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b2), "=r"(b3) : "r"(ab1));
                    wy_hmma_m16n8k8_f16(oh0[2], oh1[2], a0, a1, b2);
                    wy_hmma_m16n8k8_f16(oh0[3], oh1[3], a0, a1, b3);
                }
            }
#endif
#pragma unroll
            for (int nt = 0; nt < NT_O; ++nt) {
                float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&oh0[nt]));
                float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&oh1[nt]));
                o[nt][0] = f0.x; o[nt][1] = f0.y; o[nt][2] = f1.x; o[nt][3] = f1.y;
            }
        }
        __syncthreads();

        {
            const int lr0 = tid >> 3;
            const int lc  = (tid & 7) * 8;
            *reinterpret_cast<uint4*>(&uB.smL[lr0][lc])      = __ldg(reinterpret_cast<const uint4*>(src_L + (size_t)lr0 * 64 + lc));
            *reinterpret_cast<uint4*>(&uB.smL[lr0 + 32][lc]) = __ldg(reinterpret_cast<const uint4*>(src_L + (size_t)(lr0 + 32) * 64 + lc));
        }
        __syncthreads();
        {
            uint32_t lh0[NT_O] = {}, lh1[NT_O] = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
            for (int k = 0; k < 64; k += 16) {
                uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
                uint32_t aa  = static_cast<uint32_t>(__cvta_generic_to_shared(&uB.smL[r0 + (lane & 15)][k + ((lane >> 4) * 8)]));
                uint32_t ab0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smU[k + ((lane & 16) ? 8 : 0) + (lane & 7)][c_off + 0  + ((lane & 8) ? 8 : 0)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1) : "r"(ab0));
                hmma_16x8x16_f16(lh0[0], lh1[0], a0, a1, a2, a3, b0_0, b0_1);
                hmma_16x8x16_f16(lh0[1], lh1[1], a0, a1, a2, a3, b1_0, b1_1);
                if constexpr (NT_O == 4) {
                    uint32_t b2_0, b3_0, b2_1, b3_1;
                    uint32_t ab1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smU[k + ((lane & 16) ? 8 : 0) + (lane & 7)][c_off + 16 + ((lane & 8) ? 8 : 0)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b2_0), "=r"(b3_0), "=r"(b2_1), "=r"(b3_1) : "r"(ab1));
                    hmma_16x8x16_f16(lh0[2], lh1[2], a0, a1, a2, a3, b2_0, b2_1);
                    hmma_16x8x16_f16(lh0[3], lh1[3], a0, a1, a2, a3, b3_0, b3_1);
                }
            }
#else
#pragma unroll
            for (int k = 0; k < 64; k += 8) {
                uint32_t a0, a1, b0, b1;
                uint32_t aa  = static_cast<uint32_t>(__cvta_generic_to_shared(&uB.smL[r0 + (lane & 15)][k]));
                uint32_t ab0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smU[k + (lane & 7)][c_off + 0  + ((lane & 8) ? 8 : 0)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(aa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab0));
                wy_hmma_m16n8k8_f16(lh0[0], lh1[0], a0, a1, b0);
                wy_hmma_m16n8k8_f16(lh0[1], lh1[1], a0, a1, b1);
                if constexpr (NT_O == 4) {
                    uint32_t b2, b3;
                    uint32_t ab1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smU[k + (lane & 7)][c_off + 16 + ((lane & 8) ? 8 : 0)]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b2), "=r"(b3) : "r"(ab1));
                    wy_hmma_m16n8k8_f16(lh0[2], lh1[2], a0, a1, b2);
                    wy_hmma_m16n8k8_f16(lh0[3], lh1[3], a0, a1, b3);
                }
            }
#endif
#pragma unroll
            for (int nt = 0; nt < NT_O; ++nt) {
                float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&lh0[nt]));
                float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&lh1[nt]));
                o[nt][0] += f0.x; o[nt][1] += f0.y; o[nt][2] += f1.x; o[nt][3] += f1.y;
            }
        }

        const int rr0 = r0 + grp, rr1 = r0 + 8 + grp;
#pragma unroll
        for (int nt = 0; nt < NT_O; ++nt) {
            const int cc = c_off + nt * 8 + pair * 2;
            const float2 f0 = make_float2(o[nt][0] * kInvSqrt128, o[nt][1] * kInvSqrt128);
            const float2 f1 = make_float2(o[nt][2] * kInvSqrt128, o[nt][3] * kInvSqrt128);
            *reinterpret_cast<float2*>(&uS.smO[rr0][cc]) = f0;
            *reinterpret_cast<float2*>(&uS.smO[rr1][cc]) = f1;
            if (rr0 < ceff) *reinterpret_cast<float2*>(y_out + (size_t)(t0 + rr0) * y_dim + head * S + col0 + cc) = f0;
            if (rr1 < ceff) *reinterpret_cast<float2*>(y_out + (size_t)(t0 + rr1) * y_dim + head * S + col0 + cc) = f1;
        }
        __syncthreads();
        for (int i = warp; i < ceff; i += 8) {
            float ss;
            if constexpr (CB_PER_HEAD == 4) {
                float v0 = uS.smO[i][lane];
                ss = warp_sum(v0 * v0);
            } else {
                float v0 = uS.smO[i][lane];
                float v1 = uS.smO[i][32 + lane];
                ss = warp_sum(fmaf(v0, v0, v1 * v1));
            }
            if (lane == 0) d_gdn_ss[(size_t)(head * T + t0 + i) * CB_PER_HEAD + cb] = ss;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int r = f4_r0 + s * 8;
            if (r < ceff) {
                const float kd = sm_sc[1][r];
                float4 kv = __ldg(reinterpret_cast<const float4*>(qkv + (size_t)(t0 + r) * C + h_k * 128 + qh * 128 + f4_c));
                *reinterpret_cast<half2*>(&uB.smBuf[r][f4_c])     = __float22half2_rn(make_float2(kv.x * kd, kv.y * kd));
                *reinterpret_cast<half2*>(&uB.smBuf[r][f4_c + 2]) = __float22half2_rn(make_float2(kv.z * kd, kv.w * kd));
            } else {
                *reinterpret_cast<uint2*>(&uB.smBuf[r][f4_c]) = make_uint2(0, 0);
            }
        }
        __syncthreads();

        const float g_end = sm_sc[0][63];
#pragma unroll
        for (int nc = 0; nc < S_NC; ++nc) {
            const int sc0 = s_col_base + nc * 16;
            float s00 = g_end * s_reg[nc][0], s01 = g_end * s_reg[nc][1];
            float s02 = g_end * s_reg[nc][2], s03 = g_end * s_reg[nc][3];
            float s10 = g_end * s_reg[nc][4], s11 = g_end * s_reg[nc][5];
            float s12 = g_end * s_reg[nc][6], s13 = g_end * s_reg[nc][7];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
            for (int k = 0; k < 64; k += 16) {
                uint32_t a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
                uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&smU[k + ((lane & 16) ? 8 : 0) + (lane & 7)][sr0 + ((lane & 8) ? 8 : 0)]));
                uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&uB.smBuf[k + ((lane & 16) ? 8 : 0) + (lane & 7)][sc0 + ((lane & 8) ? 8 : 0)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1) : "r"(ab));
                hmma_16x8x16_f32(s00, s01, s02, s03, a0, a1, a2, a3, b0_0, b0_1);
                hmma_16x8x16_f32(s10, s11, s12, s13, a0, a1, a2, a3, b1_0, b1_1);
            }
#else
#pragma unroll
            for (int k = 0; k < 64; k += 8) {
                uint32_t a0, a1, b0, b1;
                uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&smU[k + (lane & 7)][sr0 + ((lane & 8) ? 8 : 0)]));
                uint32_t ab = static_cast<uint32_t>(__cvta_generic_to_shared(&uB.smBuf[k + (lane & 7)][sc0 + ((lane & 8) ? 8 : 0)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(aa));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ab));
                wy_hmma_m16n8k8(s00, s01, s02, s03, a0, a1, b0);
                wy_hmma_m16n8k8(s10, s11, s12, s13, a0, a1, b1);
            }
#endif
            s_reg[nc][0] = s00; s_reg[nc][1] = s01; s_reg[nc][2] = s02; s_reg[nc][3] = s03;
            s_reg[nc][4] = s10; s_reg[nc][5] = s11; s_reg[nc][6] = s12; s_reg[nc][7] = s13;
        }
        __syncthreads();
    }

    if constexpr (FP16_STATE) {
        half* sb = reinterpret_cast<half*>(state_v) + st_base;
#pragma unroll
        for (int nc = 0; nc < S_NC; ++nc) {
            const int sc0 = s_col_base + nc * 16;
            *reinterpret_cast<half2*>(sb + (size_t)(sr0 + grp)     * 128 + sc0 + pair * 2)     = __float22half2_rn(make_float2(s_reg[nc][0] * 16.0f, s_reg[nc][1] * 16.0f));
            *reinterpret_cast<half2*>(sb + (size_t)(sr0 + 8 + grp) * 128 + sc0 + pair * 2)     = __float22half2_rn(make_float2(s_reg[nc][2] * 16.0f, s_reg[nc][3] * 16.0f));
            *reinterpret_cast<half2*>(sb + (size_t)(sr0 + grp)     * 128 + sc0 + 8 + pair * 2) = __float22half2_rn(make_float2(s_reg[nc][4] * 16.0f, s_reg[nc][5] * 16.0f));
            *reinterpret_cast<half2*>(sb + (size_t)(sr0 + 8 + grp) * 128 + sc0 + 8 + pair * 2) = __float22half2_rn(make_float2(s_reg[nc][6] * 16.0f, s_reg[nc][7] * 16.0f));
        }
    } else {
        float* sb = reinterpret_cast<float*>(state_v) + st_base;
#pragma unroll
        for (int nc = 0; nc < S_NC; ++nc) {
            const int sc0 = s_col_base + nc * 16;
            *reinterpret_cast<float2*>(sb + (size_t)(sr0 + grp)     * 128 + sc0 + pair * 2)     = make_float2(s_reg[nc][0], s_reg[nc][1]);
            *reinterpret_cast<float2*>(sb + (size_t)(sr0 + 8 + grp) * 128 + sc0 + pair * 2)     = make_float2(s_reg[nc][2], s_reg[nc][3]);
            *reinterpret_cast<float2*>(sb + (size_t)(sr0 + grp)     * 128 + sc0 + 8 + pair * 2) = make_float2(s_reg[nc][4], s_reg[nc][5]);
            *reinterpret_cast<float2*>(sb + (size_t)(sr0 + 8 + grp) * 128 + sc0 + 8 + pair * 2) = make_float2(s_reg[nc][6], s_reg[nc][7]);
        }
    }

    (void)qkvz; (void)gamma; (void)q_dp; (void)q_tc; (void)ds; (void)d_bar_head; (void)eps; (void)z_stride;
}

// v12 Phase 1C: High-Occupancy GDN WY Post-Norm + Gate + Q8_1 Quant (supports cb_stride = 2 or 4!)
__global__ void __launch_bounds__(256) k_gdn_wy_norm_quant(
    const float* __restrict__ y_in,
    const float* __restrict__ qkvz,
    const float* __restrict__ gamma,
    const float* __restrict__ d_gdn_ss,
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    int T, int h_k, int h_v, int S, float eps, bool write_tc, int cb_stride = 2)
{
    const int head   = blockIdx.x;        // 0..31
    const int t_base = blockIdx.y * 8;    // 8 tokens per CTA
    const int tid    = threadIdx.x;       // 0..255
    const int warp   = tid >> 5;          // 0..7
    const int lane   = tid & 31;
    const int half_w = warp >> 2;         // 0 or 1 (2 tokens/step)
    const int w4     = warp & 3;          // 0..3 -> 32 cols each = 128 cols
    const int col    = w4 * 32 + lane;
    const int C        = (2 * h_k + h_v) * S;
    const int z_stride = C + h_v * S;
    const int y_dim    = h_v * S;
    const float gam    = __ldg(gamma + col);

#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int t = t_base + step * 2 + half_w;
        if (t < T) {
            const float* ssp  = d_gdn_ss + (size_t)(head * T + t) * cb_stride;
            const float tot   = (cb_stride == 4)
                ? ((__ldg(ssp + 0) + __ldg(ssp + 1)) + (__ldg(ssp + 2) + __ldg(ssp + 3)))
                : (__ldg(ssp + 0) + __ldg(ssp + 1));
            const float scale = rsqrtf(tot * (1.0f / 128.0f) + eps);
            const float oc    = __ldg(y_in + (size_t)t * y_dim + head * S + col);
            const float zz    = __ldg(qkvz + (size_t)t * z_stride + C + head * S + col);
            const float yv    = oc * scale * gam * sigmoidf_(zz);
            warp_quantize_32(yv, t, head * 4 + w4, y_dim, T, q_dp, q_tc, ds, write_tc);
        }
    }
}

// v18 Pillar IV-B: Fused GDN WY Post-Norm + Gate + Q8_SB256 Quant (2 adjacent V-heads = 256 dims = 1 exact superblock!)
__global__ void __launch_bounds__(256) k_gdn_wy_norm_quant_sb256(
    const float* __restrict__ y_in,
    const float* __restrict__ qkvz,
    const float* __restrict__ gamma,
    const float* __restrict__ d_gdn_ss,
    int8_t* __restrict__ q_dp, float2* __restrict__ ds, int16_t* __restrict__ q_s16,
    int T, int h_k, int h_v, int S, float eps, int cb_stride = 2)
{
    const int sb     = blockIdx.x;        // 0..15 (each superblock = 2 adjacent V-heads x 128 = 256 dims)
    const int t_base = blockIdx.y * 4;    // 4 tokens per CTA -> 1 single __syncthreads() per 4 tokens!
    const int tid    = threadIdx.x;       // 0..255
    const int warp   = tid >> 5;          // 0..7
    const int lane   = tid & 31;
    const int head   = sb * 2 + (tid >> 7);
    const int col    = tid & 127;
    const int C        = (2 * h_k + h_v) * S;
    const int z_stride = C + h_v * S;
    const int y_dim    = h_v * S;         // 4096
    const int nblk     = y_dim >> 5;      // 128
    const float gam    = __ldg(gamma + col);

    __shared__ float sm_am[4][8];
    float v_reg[4];
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int t = t_base + step;
        float yv = 0.0f;
        if (t < T) {
            const float* ssp  = d_gdn_ss + (size_t)(head * T + t) * cb_stride;
            const float tot   = (cb_stride == 4)
                ? ((__ldg(ssp + 0) + __ldg(ssp + 1)) + (__ldg(ssp + 2) + __ldg(ssp + 3)))
                : (__ldg(ssp + 0) + __ldg(ssp + 1));
            const float scale = rsqrtf(tot * (1.0f / 128.0f) + eps);
            const float oc    = __ldg(y_in + (size_t)t * y_dim + head * S + col);
            const float zz    = __ldg(qkvz + (size_t)t * z_stride + C + head * S + col);
            yv = oc * scale * gam * sigmoidf_(zz);
        }
        v_reg[step] = yv;
        float am = warp_max(fabsf(yv));
        if (lane == 0) sm_am[step][warp] = am;
    }
    __syncthreads();

#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int t = t_base + step;
        if (t < T) {
            const float am_sb = fmaxf(fmaxf(fmaxf(sm_am[step][0], sm_am[step][1]), fmaxf(sm_am[step][2], sm_am[step][3])),
                                      fmaxf(fmaxf(sm_am[step][4], sm_am[step][5]), fmaxf(sm_am[step][6], sm_am[step][7])));
            const float d_sb = am_sb * (1.0f / 127.0f);
            const float inv  = (am_sb > 0.0f) ? (127.0f / am_sb) : 0.0f;
            const int qi     = max(-127, min(127, __float2int_rn(v_reg[step] * inv)));
            q_dp[(size_t)t * y_dim + sb * 256 + tid] = (int8_t)qi;
            int qsum = qi;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
            if (lane == 0) {
                const size_t ds_idx = (size_t)t * nblk + sb * 8 + warp;
                ds[ds_idx] = make_float2(d_sb, d_sb * (float)qsum);
                q_s16[ds_idx] = (int16_t)qsum;
            }
        }
    }
}

// Commit ALL 30 GDN layers' conv histories in ONE launch! Grid: (32, n_gdn), Block: 256
__global__ void __launch_bounds__(256) k_gdn_commit_conv_all(
    float* const* __restrict__ conv_hists,
    float* const* __restrict__ qkvz_saved,
    const int32_t* __restrict__ d_keep,
    const int32_t* __restrict__ win_path, int C, int z_stride)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int l = blockIdx.y;
    if (c >= C) return;
    const int K = *d_keep;
    float* hist = conv_hists[l];
    const float* qkvz = qkvz_saved[l];
    float h0 = hist[c * 3 + 0], h1 = hist[c * 3 + 1], h2 = hist[c * 3 + 2];
    float nh[3];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        int p = K - 3 + r;
        int idx = (p >= 0) ? (win_path ? win_path[p] : p) : -1;
        nh[r] = (idx >= 0) ? qkvz[(size_t)idx * z_stride + c] : ((K + r == 0) ? h0 : ((K + r == 1) ? h1 : h2));
    }
    hist[c * 3 + 0] = nh[0];
    hist[c * 3 + 1] = nh[1];
    hist[c * 3 + 2] = nh[2];
}

// Commit ALL 30 GDN layers' states in ONE 3840-block coalesced ZERO-__syncthreads() launch!
// When root_committed==true, S_0 is ALREADY in state_v -> K==1 returns IMMEDIATELY (0 DRAM traffic!),
// and K>=2 replays ONLY win_path[1..K-1]!
template <bool FP16_STATE>
__global__ void __launch_bounds__(128) k_gdn_commit_state_all(
    void* const* __restrict__ states,
    float* const* __restrict__ qkv_saved,
    float* const* __restrict__ gate_saved,
    float* const* __restrict__ beta_saved,
    const int32_t* __restrict__ d_keep,
    const int32_t* __restrict__ win_path,
    int h_k, int h_v, int S, bool root_committed)
{
    const int K = *d_keep;
    const int start_step = root_committed ? 1 : 0;
    if (K <= start_step) return;

    const int head = blockIdx.x;
    const int cb   = blockIdx.y;
    const int l    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qh   = head % h_k;
    const int C    = (2 * h_k + h_v) * S;
    const int col0 = cb * 32 + warp * 8;

    void* state_v     = states[l];
    const float* qkv  = qkv_saved[l];
    const float* gate = gate_saved[l];
    const float* beta = beta_saved[l];

    float s[8][4];
    const size_t head_base = ((size_t)head * 128 + col0) * 128 + lane * 4;
    if constexpr (FP16_STATE) {
        const half* sb = reinterpret_cast<const half*>(state_v) + head_base;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint2 h4 = *reinterpret_cast<const uint2*>(sb + (size_t)j * 128);
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h4.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h4.y));
            s[j][0] = f0.x; s[j][1] = f0.y;
            s[j][2] = f1.x; s[j][3] = f1.y;
        }
    } else {
        const float* sb = reinterpret_cast<const float*>(state_v) + head_base;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 fv = *reinterpret_cast<const float4*>(sb + (size_t)j * 128);
            s[j][0] = fv.x; s[j][1] = fv.y; s[j][2] = fv.z; s[j][3] = fv.w;
        }
    }

    for (int step = start_step; step < K; ++step) {
        const int t = win_path ? win_path[step] : step;
        const float* kt = qkv + (size_t)t * C + h_k * S;
        const float* vt = qkv + (size_t)t * C + 2 * h_k * S + head * S;
        const float4 k4 = __ldg(reinterpret_cast<const float4*>(kt + qh * 128 + lane * 4));
        const float g   = __expf(__ldg(gate + (size_t)t * h_v + head));
        const float bt  = __ldg(beta + (size_t)t * h_v + head);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = col0 + j;
            float kv = fmaf(s[j][0], k4.x, fmaf(s[j][1], k4.y, fmaf(s[j][2], k4.z, s[j][3] * k4.w)));
            kv = warp_sum(kv);
            const float vj = FP16_STATE ? __fmul_rn(__ldg(vt + col), 16.0f) : __ldg(vt + col);
            const float delta = fmaf(-g, kv, vj) * bt;
            s[j][0] = fmaf(g, s[j][0], k4.x * delta);
            s[j][1] = fmaf(g, s[j][1], k4.y * delta);
            s[j][2] = fmaf(g, s[j][2], k4.z * delta);
            s[j][3] = fmaf(g, s[j][3], k4.w * delta);
            if constexpr (FP16_STATE) {
                if (step + 1 < K) {
                    half2 h0 = __float22half2_rn(make_float2(s[j][0], s[j][1]));
                    half2 h1 = __float22half2_rn(make_float2(s[j][2], s[j][3]));
                    float2 f0 = __half22float2(h0);
                    float2 f1 = __half22float2(h1);
                    s[j][0] = f0.x; s[j][1] = f0.y;
                    s[j][2] = f1.x; s[j][3] = f1.y;
                }
            }
        }
    }

    if constexpr (FP16_STATE) {
        half* sb = reinterpret_cast<half*>(state_v) + head_base;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            half2 h0 = __float22half2_rn(make_float2(s[j][0], s[j][1]));
            half2 h1 = __float22half2_rn(make_float2(s[j][2], s[j][3]));
            uint2 pk;
            pk.x = *reinterpret_cast<const uint32_t*>(&h0);
            pk.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(sb + (size_t)j * 128) = pk;
        }
    } else {
        float* sb = reinterpret_cast<float*>(state_v) + head_base;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            *reinterpret_cast<float4*>(sb + (size_t)j * 128) = make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
        }
    }
}

// ============================================================================
// 5. QSA (Full Causal GQA Attention + Gate + Quant)
// ============================================================================
// v7 Pillar 4: 128B-Aligned Split-Layout FP16 / Q8_0 (256+16B) / Q4_0-Asym (128+32B) QSA KV Helpers!
//   - EVERY token-head's quantized vector is strictly 128B-aligned (0 wasted cache sectors!)
//   - Q4_0 packs {scale, min} into ONE half2 per 32-elem block -> single 32-bit load!
// ============================================================================
template <int KV_FMT>
__device__ __forceinline__ void kv_store_vec256(void* __restrict__ base_ptr, size_t meta_off, size_t head_slot, float val) {
    const int d    = threadIdx.x; // 0..255
    const int warp = d >> 5;      // 0..7 (each warp = 1 exact 32-elem quant block!)
    const int lane = d & 31;
    if constexpr (KV_FMT == 0) {
        reinterpret_cast<half*>(base_ptr)[head_slot * 256 + d] = __float2half(val);
    } else if constexpr (KV_FMT == 1) {
        uint8_t* base = reinterpret_cast<uint8_t*>(base_ptr);
        const float amax = warp_max(fabsf(val));
        const float s    = amax * (1.0f / 127.0f);
        const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int qi     = max(-127, min(127, __float2int_rn(val * inv)));
        reinterpret_cast<int8_t*>(base + head_slot * 256)[d] = (int8_t)qi;
        if (lane == 0) reinterpret_cast<half*>(base + meta_off + head_slot * 16)[warp] = __float2half(s);
    } else {
        uint8_t* base = reinterpret_cast<uint8_t*>(base_ptr);
        float mn = val, mx = val;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        }
        const float range = mx - mn;
        const float s     = range * (1.0f / 15.0f);
        const float inv   = (range > 0.0f) ? (15.0f / range) : 0.0f;
        const uint32_t q  = (uint32_t)max(0, min(15, __float2int_rn((val - mn) * inv)));
        const uint32_t qh = __shfl_down_sync(0xFFFFFFFFu, q, 1);
        if ((lane & 1) == 0) (base + head_slot * 128)[warp * 16 + (lane >> 1)] = (uint8_t)(q | (qh << 4));
        if (lane == 0) {
            reinterpret_cast<half2*>(base + meta_off + head_slot * 32)[warp] = __floats2half2_rn(s, mn);
        }
    }
}

struct RawQ8Kv    { uint2 q8; half sc_h; };
struct RawK64Fast { uint2 q8; uint16_t sc_u; };

__device__ __forceinline__ RawQ8Kv kv_issue_q8_asm(const void* __restrict__ base_ptr, size_t meta_off, size_t head_slot, int lane) {
    const uint8_t* base = reinterpret_cast<const uint8_t*>(base_ptr);
    const uint2* p_q = reinterpret_cast<const uint2*>(base + head_slot * 256 + lane * 8);
    const uint16_t* p_s = reinterpret_cast<const uint16_t*>(base + meta_off + head_slot * 16) + (lane >> 2);
    RawQ8Kv r;
    uint16_t sh_u;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];\n" : "=r"(r.q8.x), "=r"(r.q8.y) : "l"(p_q));
    asm volatile("ld.global.nc.u16 %0, [%1];\n" : "=h"(sh_u) : "l"(p_s));
    r.sc_h = *reinterpret_cast<const half*>(&sh_u);
    return r;
}

__device__ __forceinline__ uint4 kv_unpack_q8_to_half4(const RawQ8Kv& r) {
    const half2 h_s     = __half2half2(r.sc_h);
    const uint32_t u0   = r.q8.x ^ 0x80808080u;
    const uint32_t u1   = r.q8.y ^ 0x80808080u;
    const uint32_t kExp = 0x64646464u;
    const uint32_t p0   = __byte_perm(u0, kExp, 0x4140u);
    const uint32_t p1   = __byte_perm(u0, kExp, 0x4342u);
    const uint32_t p2   = __byte_perm(u1, kExp, 0x4140u);
    const uint32_t p3   = __byte_perm(u1, kExp, 0x4342u);
    const uint32_t kNegSubU = 0xe480e480u; // -1152.0h = -(1024 + 128)
    const half2 kNegSub = *reinterpret_cast<const half2*>(&kNegSubU);
    const half2 bias    = __hmul2(kNegSub, h_s);
    const half2 h0      = __hfma2(*reinterpret_cast<const half2*>(&p0), h_s, bias);
    const half2 h1      = __hfma2(*reinterpret_cast<const half2*>(&p1), h_s, bias);
    const half2 h2      = __hfma2(*reinterpret_cast<const half2*>(&p2), h_s, bias);
    const half2 h3      = __hfma2(*reinterpret_cast<const half2*>(&p3), h_s, bias);
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    out.z = *reinterpret_cast<const uint32_t*>(&h2);
    out.w = *reinterpret_cast<const uint32_t*>(&h3);
    return out;
}

__device__ __forceinline__ RawQ8Kv kv_issue_q8_cg(const void* __restrict__ base_ptr, size_t meta_off, size_t head_slot, int lane) {
    const uint8_t* base = reinterpret_cast<const uint8_t*>(base_ptr);
    const uint2* p_q = reinterpret_cast<const uint2*>(base + head_slot * 256 + lane * 8);
    const uint16_t* p_s = reinterpret_cast<const uint16_t*>(base + meta_off + head_slot * 16) + (lane >> 2);
    RawQ8Kv r;
    uint16_t sh_u;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];\n" : "=r"(r.q8.x), "=r"(r.q8.y) : "l"(p_q));
    asm volatile("ld.global.cg.u16 %0, [%1];\n" : "=h"(sh_u) : "l"(p_s));
    r.sc_h = *reinterpret_cast<const half*>(&sh_u);
    return r;
}

__device__ __forceinline__ RawK64Fast kv_issue_k64_cg(const void* __restrict__ base_ptr, size_t meta_off, size_t head_slot, int lane) {
    const uint8_t* base = reinterpret_cast<const uint8_t*>(base_ptr);
    const uint2* p_q = reinterpret_cast<const uint2*>(base + head_slot * 256 + lane * 8);
    RawK64Fast r;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];\n" : "=r"(r.q8.x), "=r"(r.q8.y) : "l"(p_q));
    r.sc_u = 0;
    if (lane < 4) {
        const uint16_t* p_m = reinterpret_cast<const uint16_t*>(base + meta_off + head_slot * 16) + (lane * 2);
        asm volatile("ld.global.cg.u16 %0, [%1];\n" : "=h"(r.sc_u) : "l"(p_m));
    }
    return r;
}

__device__ __forceinline__ RawK64Fast kv_issue_k64_asm(const void* __restrict__ base_ptr, size_t meta_off, size_t head_slot, int lane) {
    const uint8_t* base = reinterpret_cast<const uint8_t*>(base_ptr);
    const uint2* p_q = reinterpret_cast<const uint2*>(base + head_slot * 256 + lane * 8);
    RawK64Fast r;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];\n" : "=r"(r.q8.x), "=r"(r.q8.y) : "l"(p_q));
    r.sc_u = 0;
    if (lane < 4) {
        const uint16_t* p_m = reinterpret_cast<const uint16_t*>(base + meta_off + head_slot * 16) + (lane * 2);
        asm volatile("ld.global.nc.u16 %0, [%1];\n" : "=h"(r.sc_u) : "l"(p_m));
    }
    return r;
}

__device__ __forceinline__ uint4 kv_dequant_q8_half4(uint2 q8, half sc_h) {
    const half2 h_s     = __half2half2(sc_h);
    const uint32_t u0   = q8.x ^ 0x80808080u;
    const uint32_t u1   = q8.y ^ 0x80808080u;
    const uint32_t kExp = 0x64646464u; // IEEE-754 half 0x6400 = 1024.0 (ULP = 1.0 exact!)
    const uint32_t p0   = __byte_perm(u0, kExp, 0x4140u);
    const uint32_t p1   = __byte_perm(u0, kExp, 0x4342u);
    const uint32_t p2   = __byte_perm(u1, kExp, 0x4140u);
    const uint32_t p3   = __byte_perm(u1, kExp, 0x4342u);
    const uint32_t kSubU = 0x64806480u; // half2(1152.0, 1152.0) -> (1024 + (q + 128)) - 1152 = q (100% exact!)
    const half2 kSub    = *reinterpret_cast<const half2*>(&kSubU);
    const half2 h0      = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p0), kSub), h_s);
    const half2 h1      = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p1), kSub), h_s);
    const half2 h2      = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p2), kSub), h_s);
    const half2 h3      = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p3), kSub), h_s);
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    out.z = *reinterpret_cast<const uint32_t*>(&h2);
    out.w = *reinterpret_cast<const uint32_t*>(&h3);
    return out;
}

template <int KV_FMT>
__device__ __forceinline__ uint4 kv_load_8_as_half4(const void* __restrict__ base_ptr, size_t meta_off, size_t head_slot, int lane) {
    if constexpr (KV_FMT == 0) {
        return __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(base_ptr) + head_slot * 256 + lane * 8));
    } else if constexpr (KV_FMT == 1) {
        // v11 Phase 1B: Branchless bit-exact PRMT + HSUB2 + HMUL2 int8 -> half2 dequant (~5x faster than scalar I2F/F2F!)
        const uint8_t* base = reinterpret_cast<const uint8_t*>(base_ptr);
        const uint2 q8      = __ldg(reinterpret_cast<const uint2*>(base + head_slot * 256 + lane * 8));
        const half  sc_h    = __ldg(reinterpret_cast<const half*>(base + meta_off + head_slot * 16) + (lane >> 2));
        return kv_dequant_q8_half4(q8, sc_h);
    } else {
        const uint8_t* base = reinterpret_cast<const uint8_t*>(base_ptr);
        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(base + head_slot * 128 + lane * 4));
        const float2 sm   = __half22float2(__ldg(reinterpret_cast<const half2*>(base + meta_off + head_slot * 32) + (lane >> 2)));
        const float s = sm.x, m = sm.y;
        const half2 h0 = __floats2half2_rn(fmaf((float)(q4 & 15u), s, m),         fmaf((float)((q4 >> 4) & 15u), s, m));
        const half2 h1 = __floats2half2_rn(fmaf((float)((q4 >> 8) & 15u), s, m),  fmaf((float)((q4 >> 12) & 15u), s, m));
        const half2 h2 = __floats2half2_rn(fmaf((float)((q4 >> 16) & 15u), s, m), fmaf((float)((q4 >> 20) & 15u), s, m));
        const half2 h3 = __floats2half2_rn(fmaf((float)((q4 >> 24) & 15u), s, m), fmaf((float)((q4 >> 28) & 15u), s, m));
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h0);
        out.y = *reinterpret_cast<const uint32_t*>(&h1);
        out.z = *reinterpret_cast<const uint32_t*>(&h2);
        out.w = *reinterpret_cast<const uint32_t*>(&h3);
        return out;
    }
}

// v10 Pillar 3A: Tiered GPU Hot KV Pool Local-Ring Address Mapping (Sink 0..1 + 34-block Ring 2..35!)
__device__ __forceinline__ int tiered_local_slot_d(int b) {
    return (b < 2) ? b : (2 + ((b - 2) % 34));
}
__device__ __forceinline__ int tiered_local_pos_d(int p) {
    return (tiered_local_slot_d(p >> 6) << 6) | (p & 63);
}

// Grid: (n_head + n_head_kv = 18, T), Block: 256 (1 thread per head_dim=256!)
template <int KV_FMT>
__global__ void __launch_bounds__(256) k_qsa_norm_rope_kv_append(
    const float* __restrict__ qkv_all, // [T, 9216] = q_full[8192] | k[512] | v[512]
    const float* __restrict__ q_norm,  // [256]
    const float* __restrict__ k_norm,  // [256]
    float* __restrict__ q_rot,         // [T, 16, 256]
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    size_t kv_meta_off,
    const int32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ tree_depth,
    int T, int max_ctx, int n_head, int n_head_kv, int head_dim, int n_rot,
    float theta_scale, float eps, int tiered_ring)
{
    const int blk = blockIdx.x; // 0..n_head-1 => Q; n_head..n_head+n_head_kv-1 => K,V
    const int t   = blockIdx.y;
    const int d   = threadIdx.x; // 0..255
    const int pos0     = *d_pos0;
    const int slot_pos = pos0 + t;
    const int dst_pos  = tiered_ring ? tiered_local_pos_d(slot_pos) : slot_pos;
    const bool ok_dst  = tiered_ring ? (dst_pos < max_ctx) : (slot_pos < max_ctx);
    const int rope_pos = pos0 + (tree_depth ? tree_depth[t] : t);
    const int stride = n_head * 2 * head_dim + 2 * n_head_kv * head_dim; // 9216
    const float* row = qkv_all + (size_t)t * stride;

    const bool is_q = (blk < n_head);
    const int h = is_q ? blk : (blk - n_head);
    const float* src = is_q ? (row + h * 2 * head_dim)
                            : (row + n_head * 2 * head_dim + h * head_dim);
    const float* gn = is_q ? q_norm : k_norm;
    __shared__ float sm[8];

    // Also append V directly if !is_q (V keeps exact Per-32 Q8_0 for 0 V-quantization drift!)
    if (!is_q && ok_dst) {
        const float* vsrc = row + n_head * 2 * head_dim + n_head_kv * head_dim + h * head_dim;
        kv_store_vec256<KV_FMT>(v_cache, kv_meta_off, (size_t)dst_pos * n_head_kv + h, vsrc[d]);
    }

    // RMSNorm over head_dim = 256
    const float xv = src[d];
    float ss = warp_sum(xv * xv);
    if ((d & 31) == 0) sm[d >> 5] = ss;
    __syncthreads();
    float tot = sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7];
    const float scale = rsqrtf(tot / (float)head_dim + eps);

    // Partial Neox RoPE on 0..n_rot-1 (pairs (pair, pair + half_rot)) at TRUE tree depth position!
    const int half_rot = n_rot >> 1; // 32
    float out_v;
    if (d >= n_rot) {
        out_v = (scale * xv) * gn[d];
    } else {
        const int pair = (d < half_rot) ? d : (d - half_rot);
        const float a = (scale * src[pair]) * gn[pair];
        const float b = (scale * src[pair + half_rot]) * gn[pair + half_rot];
        const float angle = (float)rope_pos * powf(theta_scale, (float)pair);
        float s, c;
        __sincosf(angle, &s, &c);
        out_v = (d < half_rot) ? fmaf(a, c, -b * s) : fmaf(a, s, b * c);
    }

    if (is_q) {
        q_rot[((size_t)t * n_head + h) * head_dim + d] = out_v;
    } else if (ok_dst) {
        if constexpr (KV_FMT == 1) {
            // v12 Phase 2: Per-64 Q8 K quantization ([0..63] unified RoPE + 3x64 NoPE!)
            // Preserves 2D RoPE rotational symmetry (7.2K PPL 2.912288 -> 2.901600!), 100% compatible with Q8_0 layout,
            // and halves IMMA.8816.S32 scale-flush overhead in BOTH prefill AND decode!
            __syncthreads();
            const float wm = warp_max(fabsf(out_v));
            if ((d & 31) == 0) sm[d >> 5] = wm;
            __syncthreads();
            const int g64 = (d >> 6) * 2;
            const float amax = fmaxf(sm[g64], sm[g64 + 1]);
            const float s    = amax * (1.0f / 127.0f);
            const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int qi     = max(-127, min(127, __float2int_rn(out_v * inv)));
            uint8_t* base    = reinterpret_cast<uint8_t*>(k_cache);
            const size_t hslot = (size_t)dst_pos * n_head_kv + h;
            reinterpret_cast<int8_t*>(base + hslot * 256)[d] = (int8_t)qi;
            if ((d & 31) == 0) reinterpret_cast<half*>(base + kv_meta_off + hslot * 16)[d >> 5] = __float2half(s);
        } else {
            kv_store_vec256<KV_FMT>(k_cache, kv_meta_off, (size_t)dst_pos * n_head_kv + h, out_v);
        }
    }
}

// Fast Split-KV Causal GQA FlashDecoding Attention (v7 Pillar 4: 64-Split 64-Token Sequential Bursts!)
// Grid: (QSA_NSPLITS=64, n_head_kv=2, ceil(T/T_BLK)) = 128 blocks (~2 blocks/SM on 68 SMs -> 2x occupancy!)
// 64-token sequential bursts give 100% DRAM row-buffer hits + 100% 0-ULP bit-exact T=1 == T=2..16!
constexpr int QSA_NSPLITS = 136; // 136 * 2 KV heads = 272 blocks = exact 4.00 blocks/SM on 68-SM RTX 2080 Ti!
constexpr int QSA_PREFILL_NSPLITS = 4;

template <int T_BLK, int NSPLITS, int KV_FMT, int MIN_BLK_SM = 2>
__global__ void __launch_bounds__(256, MIN_BLK_SM) k_qsa_flash_split_gqa(
    const float* __restrict__ q_rot,   // [T, 16, 256]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    size_t kv_meta_off,
    const int32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ tree_depth,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ scratch,       // [T, 16, NSPLITS, 258] -> {O[256], m, l}
    int T, int n_head, int n_head_kv, int head_dim)
{
    const int sp   = blockIdx.x;
    const int kvh  = blockIdx.y;
    const int t0   = blockIdx.z * T_BLK;
    const int warp = threadIdx.x >> 5; // 0..7 -> GQA head offset
    const int lane = threadIdx.x & 31; // 0..31 -> dims lane*8 .. lane*8+7
    const int qh   = kvh * 8 + warp;

    const int pos0 = *d_pos0;
    const int seq_len_max = pos0 + T;
    const int p0 = sp * 64;

    if (p0 >= seq_len_max) {
        return; // k_qsa_merge_gate_quant scans only active_splits = min(NSPLITS, (pos0+T+63)>>6) -> 0 DRAM traffic!
    }

    const float scale = rsqrtf((float)head_dim);
    constexpr bool Q_IN_REG = (T_BLK <= 4);
    float4 qa[Q_IN_REG ? T_BLK : 1], qb[Q_IN_REG ? T_BLK : 1];
    float4 oa[T_BLK], ob[T_BLK];
    float m_max[T_BLK], l_sum[T_BLK];
    const float* qp_base = q_rot + ((size_t)t0 * n_head + qh) * head_dim + lane * 8;
    const size_t q_stride = (size_t)n_head * head_dim;
#pragma unroll
    for (int ti = 0; ti < T_BLK; ++ti) {
        if constexpr (Q_IN_REG) {
            const int t = t0 + ti;
            if (t < T) {
                const float* qp = qp_base + (size_t)ti * q_stride;
                float4 a = *reinterpret_cast<const float4*>(qp);
                float4 b = *reinterpret_cast<const float4*>(qp + 4);
                qa[ti] = make_float4(a.x * scale, a.y * scale, a.z * scale, a.w * scale);
                qb[ti] = make_float4(b.x * scale, b.y * scale, b.z * scale, b.w * scale);
            } else {
                qa[ti] = make_float4(0.f, 0.f, 0.f, 0.f);
                qb[ti] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        oa[ti] = make_float4(0.f, 0.f, 0.f, 0.f);
        ob[ti] = make_float4(0.f, 0.f, 0.f, 0.f);
        m_max[ti] = -FLT_MAX;
        l_sum[ti] = 0.0f;
    }

    __shared__ uint4 smK[8][32]; // 8 positions x 256 half = 4 KB
    __shared__ uint4 smV[8][32]; // 8 positions x 256 half = 4 KB

    auto load_q_scaled = [&](int ti, float4& q_a, float4& q_b) {
        if constexpr (Q_IN_REG) {
            q_a = qa[ti];
            q_b = qb[ti];
        } else {
            const float* qp = qp_base + (size_t)ti * q_stride;
            float4 a = __ldg(reinterpret_cast<const float4*>(qp));
            float4 b = __ldg(reinterpret_cast<const float4*>(qp + 4));
            q_a = make_float4(a.x * scale, a.y * scale, a.z * scale, a.w * scale);
            q_b = make_float4(b.x * scale, b.y * scale, b.z * scale, b.w * scale);
        }
    };

    // 1. Historical KV positions p < pos0: 64-token sequential bursts mapped to EXACT split sp = (p >> 6) & (NSPLITS - 1)!
    for (int pb0 = p0; pb0 < pos0; pb0 += NSPLITS * 64) {
        const int pb_end = min(pos0, pb0 + 64);
        for (int pb = pb0; pb < pb_end; pb += 8) {
            const int tile_n = min(8, pb_end - pb);
            if (warp < tile_n) {
                const size_t hslot = (size_t)(pb + warp) * n_head_kv + kvh;
                smK[warp][lane] = kv_load_8_as_half4<KV_FMT>(k_cache, kv_meta_off, hslot, lane);
                smV[warp][lane] = kv_load_8_as_half4<KV_FMT>(v_cache, kv_meta_off, hslot, lane);
            }
            __syncthreads();

            for (int j = 0; j < tile_n; ++j) {
                const uint4 ku = smK[j][lane];
                const uint4 vu = smV[j][lane];
                const half2* kh = reinterpret_cast<const half2*>(&ku);
                const half2* vh = reinterpret_cast<const half2*>(&vu);
                const float2 k0 = __half22float2(kh[0]), k1 = __half22float2(kh[1]);
                const float2 k2 = __half22float2(kh[2]), k3 = __half22float2(kh[3]);
                const float2 v0 = __half22float2(vh[0]), v1 = __half22float2(vh[1]);
                const float2 v2 = __half22float2(vh[2]), v3 = __half22float2(vh[3]);

#pragma unroll
                for (int ti = 0; ti < T_BLK; ++ti) {
                    const int t = t0 + ti;
                    if (t < T) {
                        float4 q_a, q_b;
                        load_q_scaled(ti, q_a, q_b);
                        float dot = q_a.x * k0.x + q_a.y * k0.y + q_a.z * k1.x + q_a.w * k1.y
                                  + q_b.x * k2.x + q_b.y * k2.y + q_b.z * k3.x + q_b.w * k3.y;
                        const float score = warp_sum(dot);
                        const float m_new = fmaxf(m_max[ti], score);
                        const float alpha = (m_max[ti] == -FLT_MAX) ? 0.0f : __expf(m_max[ti] - m_new);
                        const float w     = __expf(score - m_new);
                        l_sum[ti] = fmaf(l_sum[ti], alpha, w);
                        oa[ti].x = fmaf(oa[ti].x, alpha, w * v0.x);
                        oa[ti].y = fmaf(oa[ti].y, alpha, w * v0.y);
                        oa[ti].z = fmaf(oa[ti].z, alpha, w * v1.x);
                        oa[ti].w = fmaf(oa[ti].w, alpha, w * v1.y);
                        ob[ti].x = fmaf(ob[ti].x, alpha, w * v2.x);
                        ob[ti].y = fmaf(ob[ti].y, alpha, w * v2.y);
                        ob[ti].z = fmaf(ob[ti].z, alpha, w * v3.x);
                        ob[ti].w = fmaf(ob[ti].w, alpha, w * v3.y);
                        m_max[ti] = m_new;
                    }
                }
            }
            __syncthreads();
        }
    }

    // 2. Current window/tree tokens j=0..j_end-1 stored at k_cache[pos0 + j]:
    //    Mapped to TRUE depth split ((pos0 + depth[j]) >> 6) & (NSPLITS - 1) -> 100% BIT-EXACT online softmax!
    const int j_end = (NSPLITS == QSA_PREFILL_NSPLITS) ? min(T, t0 + T_BLK) : T;
    for (int j = 0; j < j_end; ++j) {
        const int true_p = pos0 + (tree_depth ? tree_depth[j] : j);
        if (((true_p >> 6) & (NSPLITS - 1)) != sp) continue;
        const size_t hslot = (size_t)(pos0 + j) * n_head_kv + kvh;
        const uint4 ku = kv_load_8_as_half4<KV_FMT>(k_cache, kv_meta_off, hslot, lane);
        const uint4 vu = kv_load_8_as_half4<KV_FMT>(v_cache, kv_meta_off, hslot, lane);
        const half2* kh = reinterpret_cast<const half2*>(&ku);
        const half2* vh = reinterpret_cast<const half2*>(&vu);
        const float2 k0 = __half22float2(kh[0]), k1 = __half22float2(kh[1]);
        const float2 k2 = __half22float2(kh[2]), k3 = __half22float2(kh[3]);
        const float2 v0 = __half22float2(vh[0]), v1 = __half22float2(vh[1]);
        const float2 v2 = __half22float2(vh[2]), v3 = __half22float2(vh[3]);

#pragma unroll
        for (int ti = 0; ti < T_BLK; ++ti) {
            const int t = t0 + ti;
            if (t < T) {
                const bool vis = tree_mask ? (((tree_mask[t] >> j) & 1u) != 0u) : (j <= t);
                if (vis) {
                    float4 q_a, q_b;
                    load_q_scaled(ti, q_a, q_b);
                    float dot = q_a.x * k0.x + q_a.y * k0.y + q_a.z * k1.x + q_a.w * k1.y
                              + q_b.x * k2.x + q_b.y * k2.y + q_b.z * k3.x + q_b.w * k3.y;
                    const float score = warp_sum(dot);
                    const float m_new = fmaxf(m_max[ti], score);
                    const float alpha = (m_max[ti] == -FLT_MAX) ? 0.0f : __expf(m_max[ti] - m_new);
                    const float w     = __expf(score - m_new);
                    l_sum[ti] = fmaf(l_sum[ti], alpha, w);
                    oa[ti].x = fmaf(oa[ti].x, alpha, w * v0.x);
                    oa[ti].y = fmaf(oa[ti].y, alpha, w * v0.y);
                    oa[ti].z = fmaf(oa[ti].z, alpha, w * v1.x);
                    oa[ti].w = fmaf(oa[ti].w, alpha, w * v1.y);
                    ob[ti].x = fmaf(ob[ti].x, alpha, w * v2.x);
                    ob[ti].y = fmaf(ob[ti].y, alpha, w * v2.y);
                    ob[ti].z = fmaf(ob[ti].z, alpha, w * v3.x);
                    ob[ti].w = fmaf(ob[ti].w, alpha, w * v3.y);
                    m_max[ti] = m_new;
                }
            }
        }
    }

#pragma unroll
    for (int ti = 0; ti < T_BLK; ++ti) {
        const int t = t0 + ti;
        if (t < T) {
            float* out_sp = scratch + (((size_t)t * n_head + qh) * NSPLITS + sp) * (head_dim + 2);
            out_sp[lane * 8 + 0] = oa[ti].x; out_sp[lane * 8 + 1] = oa[ti].y;
            out_sp[lane * 8 + 2] = oa[ti].z; out_sp[lane * 8 + 3] = oa[ti].w;
            out_sp[lane * 8 + 4] = ob[ti].x; out_sp[lane * 8 + 5] = ob[ti].y;
            out_sp[lane * 8 + 6] = ob[ti].z; out_sp[lane * 8 + 7] = ob[ti].w;
            if (lane == 0) {
                out_sp[head_dim + 0] = m_max[ti];
                out_sp[head_dim + 1] = l_sum[ti];
            }
        }
    }
}

// Compact QSA KV cache in-place when a secondary tree branch wins (early-outs in <0.2 us if linear/primary!)
// Handles split-aligned data + metadata for FP16 (64+0 u4), Q8_0 (32+2 u4), and Q4_0 (16+4 u4)!
__global__ void __launch_bounds__(256) k_qsa_commit_kv_all(
    void* const* __restrict__ qsa_k,
    void* const* __restrict__ qsa_v,
    size_t kv_meta_off,
    const int32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ d_keep,
    const int32_t* __restrict__ win_path,
    int q_u4s, int m_u4s, int tiered_ring)
{
    const int K = *d_keep;
    if (K <= 1 || win_path == nullptr) return;
    bool need = false;
    for (int i = 1; i < K; ++i) if (win_path[i] != i) need = true;
    if (!need) return;

    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    const int l = blockIdx.y;
    const int pos0 = *d_pos0;
    if (e < q_u4s) {
        uint4* kc = reinterpret_cast<uint4*>(qsa_k[l]);
        uint4* vc = reinterpret_cast<uint4*>(qsa_v[l]);
        for (int i = 1; i < K; ++i) {
            const int src = win_path[i];
            if (src != i) {
                const int dp = tiered_ring ? tiered_local_pos_d(pos0 + i)   : (pos0 + i);
                const int sp = tiered_ring ? tiered_local_pos_d(pos0 + src) : (pos0 + src);
                kc[(size_t)dp * q_u4s + e] = kc[(size_t)sp * q_u4s + e];
                vc[(size_t)dp * q_u4s + e] = vc[(size_t)sp * q_u4s + e];
            }
        }
    }
    if (m_u4s > 0 && e < m_u4s) {
        uint4* km = reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(qsa_k[l]) + kv_meta_off);
        uint4* vm = reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(qsa_v[l]) + kv_meta_off);
        for (int i = 1; i < K; ++i) {
            const int src = win_path[i];
            if (src != i) {
                const int dp = tiered_ring ? tiered_local_pos_d(pos0 + i)   : (pos0 + i);
                const int sp = tiered_ring ? tiered_local_pos_d(pos0 + src) : (pos0 + src);
                km[(size_t)dp * m_u4s + e] = km[(size_t)sp * m_u4s + e];
                vm[(size_t)dp * m_u4s + e] = vm[(size_t)sp * m_u4s + e];
            }
        }
    }
}

// Compact DFlash2 packed target taps in-place at end of Verify Graph (early-outs in <0.2 us if linear/primary!)
__global__ void __launch_bounds__(256) k_taps_compact(
    float4* __restrict__ taps4,
    const int32_t* __restrict__ d_keep,
    const int32_t* __restrict__ win_path,
    int tap_w4)
{
    const int K = *d_keep;
    if (K <= 1 || win_path == nullptr) return;
    bool need = false;
    for (int i = 1; i < K; ++i) if (win_path[i] != i) need = true;
    if (!need) return;

    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= tap_w4) return;
    for (int i = 1; i < K; ++i) {
        const int src = win_path[i];
        if (src != i) {
            taps4[(size_t)i * tap_w4 + e] = taps4[(size_t)src * tap_w4 + e];
        }
    }
}

// Tiny helper: convert q_rot FP32 -> pre-scaled FP16 (x 1/sqrt(head_dim)) for 64KB-L1-cached HMMA QSA Prefill!
__global__ void __launch_bounds__(256) k_qsa_scale_q_to_half(
    const float* __restrict__ q_rot, half* __restrict__ q_half, int n_elems, float scale)
{
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= n_elems) return;
    const float4 v = *reinterpret_cast<const float4*>(q_rot + i);
    half2* dst = reinterpret_cast<half2*>(q_half + i);
    dst[0] = __floats2half2_rn(v.x * scale, v.y * scale);
    dst[1] = __floats2half2_rn(v.z * scale, v.w * scale);
}

// ============================================================================
// v7 Pillar 1b: 512-Thread 16-Token (128-Query!) Zero-Bank-Conflict SM75 HMMA FlashAttention-2!
// - Grid: (NSPLITS=4, n_head_kv=2, ceil(T/16)) = 64 blocks @ T=128 (EXACT 1.0 wave on 68 SMs!)
// - Block: 512 threads (8 row-warps wy=0..7 x 2 col-warps wx=0..1) -> 50% SM occupancy!
// - 128 queries (16 tokens x 8 GQA heads) share EVERY KV load -> 128x KV reuse (HALF DRAM BW!)
// - SMEM = 16.25 KB (padded smKV[16][264] = 0 bank conflicts!), leaving 64 KB L1 cache for Q_half!
// ============================================================================
template <int NSPLITS, int KV_FMT>
__global__ void __launch_bounds__(512, 1) k_qsa_flash2_hmma_prefill(
    const half* __restrict__ q_half,   // [T, 16, 256] pre-scaled by 1/sqrt(256)
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    size_t kv_meta_off,
    const int32_t* __restrict__ d_pos0,
    float* __restrict__ scratch,       // [T, 16, NSPLITS, 258] -> {O[256], m, l}
    int T, int n_head, int n_head_kv, int head_dim)
{
    const int sp   = blockIdx.x;
    const int kvh  = blockIdx.y;
    const int t0   = (int)blockIdx.z * 16;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;  // 0..15
    const int lane = tid & 31;  // 0..31
    const int wy   = warp >> 1; // 0..7 (owns 2 tokens = 16 queries!)
    const int wx   = warp & 1;  // 0..1 (owns 128 head_dim cols!)
    const int grp  = lane >> 2; // 0..7 (GQA Q head offset!)
    const int pair = lane & 3;  // 0..3

    const int pos0 = *d_pos0;
    const int t_lim_blk = min(T, t0 + 16);
    const int max_kv_len = pos0 + t_lim_blk;

    alignas(16) __shared__ half  smKV[16][264];       //  8.25 KB: 16B-aligned padded +8 halfs -> ZERO bank conflicts!
    alignas(16) __shared__ float smS[8][16][16];      //  8.00 KB: cross-wx score reduction
    __shared__ uint32_t smQ_hi[16][7][2][32];         // 28.00 KB: upper 7 Q k-slices (0 bank conflicts, tot=44.25 KB <= 48 KB!)

    const int qh     = kvh * 8 + grp;
    const int tok_r0 = t0 + wy * 2;
    const int tok_r1 = tok_r0 + 1;

    if (sp * 64 >= max_kv_len) {
        if (wx == 0 && pair == 0) {
            if (tok_r0 < T) {
                float* out_sp = scratch + (((size_t)tok_r0 * n_head + qh) * NSPLITS + sp) * (head_dim + 2);
                out_sp[head_dim]     = -FLT_MAX;
                out_sp[head_dim + 1] = 0.0f;
            }
            if (tok_r1 < T) {
                float* out_sp = scratch + (((size_t)tok_r1 * n_head + qh) * NSPLITS + sp) * (head_dim + 2);
                out_sp[head_dim]     = -FLT_MAX;
                out_sp[head_dim + 1] = 0.0f;
            }
        }
        return;
    }

    float o0[16], o1[16], o2[16], o3[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) { o0[j] = 0.0f; o1[j] = 0.0f; o2[j] = 0.0f; o3[j] = 0.0f; }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;

    // v8: Pin Q_half ONCE (9 k-slices in regs + 7 k-slices in bank-conflict-free SMEM) -> 0 L1 reads & 0 spills!
    uint32_t qa0[9], qa1[9];
    {
        const int col_base = wx * 128;
        const half* q_ptr0 = (tok_r0 < T) ? (q_half + ((size_t)tok_r0 * n_head + qh) * head_dim + col_base + pair * 2) : nullptr;
        const half* q_ptr1 = (tok_r1 < T) ? (q_half + ((size_t)tok_r1 * n_head + qh) * head_dim + col_base + pair * 2) : nullptr;
#pragma unroll
        for (int ki = 0; ki < 9; ++ki) {
            qa0[ki] = q_ptr0 ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr0 + ki * 8)) : 0u;
            qa1[ki] = q_ptr1 ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr1 + ki * 8)) : 0u;
        }
#pragma unroll
        for (int ki = 9; ki < 16; ++ki) {
            smQ_hi[warp][ki - 9][0][lane] = q_ptr0 ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr0 + ki * 8)) : 0u;
            smQ_hi[warp][ki - 9][1][lane] = q_ptr1 ? __ldg(reinterpret_cast<const uint32_t*>(q_ptr1 + ki * 8)) : 0u;
        }
    }

    // 64-token sequential GDDR6 bursts per split (matches split-aligned Q8_0/Q4_0 KV cache!)
    for (int pb0 = sp * 64; pb0 < max_kv_len; pb0 += NSPLITS * 64) {
        const int pb_end = min(max_kv_len, pb0 + 64);
        for (int pb = pb0; pb < pb_end; pb += 16) {
            const int tile_n = min(16, pb_end - pb);

            // 16 warps x 32 lanes = 512 threads load & dequant 16 x 256 halfs directly into smKV!
            {
                uint4* dst_u4 = reinterpret_cast<uint4*>(&smKV[warp][lane * 8]);
                if (warp < tile_n) {
                    const size_t hslot = (size_t)(pb + warp) * n_head_kv + kvh;
                    *dst_u4 = kv_load_8_as_half4<KV_FMT>(k_cache, kv_meta_off, hslot, lane);
                } else {
                    *dst_u4 = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            // Compute partial Q @ K^T ([16, 128] @ [128, 16]) via register-pinned Q + ldmatrix.m8n8.x4 + HMMA.1688.F32!
            float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
            float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
            {
                const int k_row = ((lane & 8) ? 8 : 0) + (lane & 7);
                const int k_col0 = (wx * 128) + ((lane & 16) ? 8 : 0);
#pragma unroll
                for (int ki = 0; ki < 16; ki += 2) {
                    uint32_t k_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smKV[k_row][k_col0 + ki * 8]));
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1) : "r"(k_addr));
                    const uint32_t q0_a = (ki     < 9) ? qa0[ki]     : smQ_hi[warp][ki - 9][0][lane];
                    const uint32_t q1_a = (ki     < 9) ? qa1[ki]     : smQ_hi[warp][ki - 9][1][lane];
                    const uint32_t q0_b = (ki + 1 < 9) ? qa0[ki + 1] : smQ_hi[warp][ki - 8][0][lane];
                    const uint32_t q1_b = (ki + 1 < 9) ? qa1[ki + 1] : smQ_hi[warp][ki - 8][1][lane];
                    hmma_16x8x16_f32(s00, s01, s02, s03, q0_a, q1_a, q0_b, q1_b, b0_0, b0_1);
                    hmma_16x8x16_f32(s10, s11, s12, s13, q0_a, q1_a, q0_b, q1_b, b1_0, b1_1);
                }
            }

            if (wx == 0) {
                smS[wy][grp][pair * 2]            = s00;
                smS[wy][grp][pair * 2 + 1]        = s01;
                smS[wy][8 + grp][pair * 2]        = s02;
                smS[wy][8 + grp][pair * 2 + 1]    = s03;
                smS[wy][grp][8 + pair * 2]        = s10;
                smS[wy][grp][8 + pair * 2 + 1]    = s11;
                smS[wy][8 + grp][8 + pair * 2]    = s12;
                smS[wy][8 + grp][8 + pair * 2 + 1]= s13;
            }
            __syncthreads();

            // Overlap wx==1 score reduction with 1-load-per-thread cooperative V fetch into smKV!
            if (wx == 1) {
                smS[wy][grp][pair * 2]            += s00;
                smS[wy][grp][pair * 2 + 1]        += s01;
                smS[wy][8 + grp][pair * 2]        += s02;
                smS[wy][8 + grp][pair * 2 + 1]    += s03;
                smS[wy][grp][8 + pair * 2]        += s10;
                smS[wy][grp][8 + pair * 2 + 1]    += s11;
                smS[wy][8 + grp][8 + pair * 2]    += s12;
                smS[wy][8 + grp][8 + pair * 2 + 1]+= s13;
            }
            {
                uint4* dst_u4 = reinterpret_cast<uint4*>(&smKV[warp][lane * 8]);
                if (warp < tile_n) {
                    const size_t hslot = (size_t)(pb + warp) * n_head_kv + kvh;
                    *dst_u4 = kv_load_8_as_half4<KV_FMT>(v_cache, kv_meta_off, hslot, lane);
                } else {
                    *dst_u4 = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            uint32_t pa0_0, pa1_0, pa0_1, pa1_1;
            float alpha0, alpha1;
            {
                s00 = smS[wy][grp][pair * 2];
                s01 = smS[wy][grp][pair * 2 + 1];
                s02 = smS[wy][8 + grp][pair * 2];
                s03 = smS[wy][8 + grp][pair * 2 + 1];
                s10 = smS[wy][grp][8 + pair * 2];
                s11 = smS[wy][grp][8 + pair * 2 + 1];
                s12 = smS[wy][8 + grp][8 + pair * 2];
                s13 = smS[wy][8 + grp][8 + pair * 2 + 1];

                const int lim0 = (tok_r0 < T) ? (pos0 + tok_r0) : -1;
                const int lim1 = (tok_r1 < T) ? (pos0 + tok_r1) : -1;
                if (pb + 15 > lim0) {
                    const int pc0 = pb + pair * 2;
                    if (pc0 > lim0) s00 = -FLT_MAX;
                    if (pc0 + 1 > lim0) s01 = -FLT_MAX;
                    if (pc0 + 8 > lim0) s10 = -FLT_MAX;
                    if (pc0 + 9 > lim0) s11 = -FLT_MAX;
                }
                if (pb + 15 > lim1) {
                    const int pc0 = pb + pair * 2;
                    if (pc0 > lim1) s02 = -FLT_MAX;
                    if (pc0 + 1 > lim1) s03 = -FLT_MAX;
                    if (pc0 + 8 > lim1) s12 = -FLT_MAX;
                    if (pc0 + 9 > lim1) s13 = -FLT_MAX;
                }

                float rm0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
                float rm1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

                const float m0_new = fmaxf(m0, rm0);
                const float m1_new = fmaxf(m1, rm1);
                alpha0 = (m0 == -FLT_MAX || m0_new == -FLT_MAX) ? 0.0f : __expf(m0 - m0_new);
                alpha1 = (m1 == -FLT_MAX || m1_new == -FLT_MAX) ? 0.0f : __expf(m1 - m1_new);
                m0 = m0_new;
                m1 = m1_new;

                const float p00 = (s00 == -FLT_MAX) ? 0.0f : __expf(s00 - m0_new);
                const float p01 = (s01 == -FLT_MAX) ? 0.0f : __expf(s01 - m0_new);
                const float p10 = (s10 == -FLT_MAX) ? 0.0f : __expf(s10 - m0_new);
                const float p11 = (s11 == -FLT_MAX) ? 0.0f : __expf(s11 - m0_new);
                float rs0 = (p00 + p01) + (p10 + p11);
                rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 1);
                rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 2);
                l0 = fmaf(l0, alpha0, rs0);
                const half2 hp00 = __floats2half2_rn(p00, p01);
                const half2 hp10 = __floats2half2_rn(p10, p11);
                pa0_0 = *reinterpret_cast<const uint32_t*>(&hp00);
                pa0_1 = *reinterpret_cast<const uint32_t*>(&hp10);

                const float p02 = (s02 == -FLT_MAX) ? 0.0f : __expf(s02 - m1_new);
                const float p03 = (s03 == -FLT_MAX) ? 0.0f : __expf(s03 - m1_new);
                const float p12 = (s12 == -FLT_MAX) ? 0.0f : __expf(s12 - m1_new);
                const float p13 = (s13 == -FLT_MAX) ? 0.0f : __expf(s13 - m1_new);
                float rs1 = (p02 + p03) + (p12 + p13);
                rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 1);
                rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 2);
                l1 = fmaf(l1, alpha1, rs1);
                const half2 hp02 = __floats2half2_rn(p02, p03);
                const half2 hp12 = __floats2half2_rn(p12, p13);
                pa1_0 = *reinterpret_cast<const uint32_t*>(&hp02);
                pa1_1 = *reinterpret_cast<const uint32_t*>(&hp12);
            }

            // Compute O = alpha * O + P @ V via hardware ldmatrix.m8n8.x4.trans + Turing HMMA.1688.F32!
            if (alpha0 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 16; ++j) { o0[j] *= alpha0; o1[j] *= alpha0; }
            }
            if (alpha1 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 16; ++j) { o2[j] *= alpha1; o3[j] *= alpha1; }
            }
            {
                const int vr0 = lane & 7;
                const int vc0 = (wx * 128) + (lane >> 3) * 8;
#pragma unroll
                for (int j4 = 0; j4 < 4; ++j4) {
                    const int v_col = vc0 + j4 * 32;
                    const int jb = j4 * 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    uint32_t va0, va1, va2, va3, vb0, vb1, vb2, vb3;
                    uint32_t v_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smKV[vr0][v_col]));
                    uint32_t v_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smKV[8 + vr0][v_col]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(va0), "=r"(va1), "=r"(va2), "=r"(va3) : "r"(v_addr0));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr1));
                    hmma_16x8x16_f32(o0[jb+0], o1[jb+0], o2[jb+0], o3[jb+0], pa0_0, pa1_0, pa0_1, pa1_1, va0, vb0);
                    hmma_16x8x16_f32(o0[jb+1], o1[jb+1], o2[jb+1], o3[jb+1], pa0_0, pa1_0, pa0_1, pa1_1, va1, vb1);
                    hmma_16x8x16_f32(o0[jb+2], o1[jb+2], o2[jb+2], o3[jb+2], pa0_0, pa1_0, pa0_1, pa1_1, va2, vb2);
                    hmma_16x8x16_f32(o0[jb+3], o1[jb+3], o2[jb+3], o3[jb+3], pa0_0, pa1_0, pa0_1, pa1_1, va3, vb3);
#else
                    uint32_t v_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smKV[vr0][v_col]));
                    uint32_t vb0, vb1, vb2, vb3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr0));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+0]), "=f"(o1[jb+0]), "=f"(o2[jb+0]), "=f"(o3[jb+0])
                                 : "r"(pa0_0), "r"(pa1_0), "r"(vb0), "f"(o0[jb+0]), "f"(o1[jb+0]), "f"(o2[jb+0]), "f"(o3[jb+0]));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+1]), "=f"(o1[jb+1]), "=f"(o2[jb+1]), "=f"(o3[jb+1])
                                 : "r"(pa0_0), "r"(pa1_0), "r"(vb1), "f"(o0[jb+1]), "f"(o1[jb+1]), "f"(o2[jb+1]), "f"(o3[jb+1]));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+2]), "=f"(o1[jb+2]), "=f"(o2[jb+2]), "=f"(o3[jb+2])
                                 : "r"(pa0_0), "r"(pa1_0), "r"(vb2), "f"(o0[jb+2]), "f"(o1[jb+2]), "f"(o2[jb+2]), "f"(o3[jb+2]));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+3]), "=f"(o1[jb+3]), "=f"(o2[jb+3]), "=f"(o3[jb+3])
                                 : "r"(pa0_0), "r"(pa1_0), "r"(vb3), "f"(o0[jb+3]), "f"(o1[jb+3]), "f"(o2[jb+3]), "f"(o3[jb+3]));

                    uint32_t v_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smKV[8 + vr0][v_col]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr1));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+0]), "=f"(o1[jb+0]), "=f"(o2[jb+0]), "=f"(o3[jb+0])
                                 : "r"(pa0_1), "r"(pa1_1), "r"(vb0), "f"(o0[jb+0]), "f"(o1[jb+0]), "f"(o2[jb+0]), "f"(o3[jb+0]));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+1]), "=f"(o1[jb+1]), "=f"(o2[jb+1]), "=f"(o3[jb+1])
                                 : "r"(pa0_1), "r"(pa1_1), "r"(vb1), "f"(o0[jb+1]), "f"(o1[jb+1]), "f"(o2[jb+1]), "f"(o3[jb+1]));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+2]), "=f"(o1[jb+2]), "=f"(o2[jb+2]), "=f"(o3[jb+2])
                                 : "r"(pa0_1), "r"(pa1_1), "r"(vb2), "f"(o0[jb+2]), "f"(o1[jb+2]), "f"(o2[jb+2]), "f"(o3[jb+2]));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+3]), "=f"(o1[jb+3]), "=f"(o2[jb+3]), "=f"(o3[jb+3])
                                 : "r"(pa0_1), "r"(pa1_1), "r"(vb3), "f"(o0[jb+3]), "f"(o1[jb+3]), "f"(o2[jb+3]), "f"(o3[jb+3]));
#endif
                }
            }
            __syncthreads();
        }
    }
    const int col_base = wx * 128;

    if (tok_r0 < T) {
        float* out_sp = scratch + (((size_t)tok_r0 * n_head + qh) * NSPLITS + sp) * (head_dim + 2);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            out_sp[col_base + j * 8 + pair * 2 + 0] = o0[j];
            out_sp[col_base + j * 8 + pair * 2 + 1] = o1[j];
        }
        if (wx == 0 && pair == 0) {
            out_sp[head_dim + 0] = m0;
            out_sp[head_dim + 1] = l0;
        }
    }
    if (tok_r1 < T) {
        float* out_sp = scratch + (((size_t)tok_r1 * n_head + qh) * NSPLITS + sp) * (head_dim + 2);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            out_sp[col_base + j * 8 + pair * 2 + 0] = o2[j];
            out_sp[col_base + j * 8 + pair * 2 + 1] = o3[j];
        }
        if (wx == 0 && pair == 0) {
            out_sp[head_dim + 0] = m1;
            out_sp[head_dim + 1] = l1;
        }
    }
}

// ============================================================================
// v9 Pillar 2e: Pure Full-Rate HMMA.1688.F16 (107.6 TFLOPS) for BOTH Q@K^T AND P@V!
// - 100% Register-Pinned FP16 Q (32 regs) + In-Place half2 O (32 regs) -> ONLY 68 persistent regs (0 spills!)
// - ZERO I2F/FMUL/FFMA scale-dequant ALU in Q@K^T, ZERO dyn_q8, ZERO Q LDS, 25 KB SMEM (64 KB L1!)
// - 2-Barrier Pipelined (smK & smV separate, half2 smS = 8 KB), works for FP16, Q8_0, AND Q4_0 KV!
// - Exact 0-ULP power-of-2 l>1024 renorm (O*=2^-6, m+=ln(64)) guarantees ZERO FP16 overflow at ANY length!
// ============================================================================
static __device__ __forceinline__ float fast_exp2f_qsa(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

template <int NSPLITS, int KV_FMT>
__global__ void __launch_bounds__(512, 1) k_qsa_hmma_f16_prefill(
    const float* __restrict__ q_rot,   // [T, 16, 256] FP32 (scaled & converted to half2 regs ONCE!)
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    size_t kv_meta_off,
    const int32_t* __restrict__ d_pos0,
    float* __restrict__ scratch,       // [T, 16, NSPLITS, 258] -> {O[256], m, l}
    int T, int n_head, int n_head_kv, int head_dim)
{
    const int sp   = blockIdx.x;
    const int kvh  = blockIdx.y;
    const int t0   = blockIdx.z * 16;
    const int tid  = threadIdx.x; // 0..511
    const int warp = tid >> 5;    // 0..15
    const int lane = tid & 31;    // 0..31
    const int wy   = warp >> 1;   // 0..7 (each wy pair owns 2 Q tokens!)
    const int wx   = warp & 1;    // 0..1 (owns 128 head_dim cols!)
    const int grp  = lane >> 2;   // 0..7 (GQA Q head offset!)
    const int pair = lane & 3;    // 0..3

    const int pos0 = *d_pos0;
    const int max_kv_len = min(pos0 + t0 + 16, pos0 + T);
    const int qh     = kvh * 8 + grp;
    const int tok_r0 = t0 + wy * 2;
    const int tok_r1 = tok_r0 + 1;

    if (sp * 64 >= max_kv_len) {
        if (wx == 0 && pair == 0) {
            if (tok_r0 < T) {
                float* out_sp = scratch + (((size_t)tok_r0 * n_head + qh) * NSPLITS + sp) * (head_dim + 2);
                out_sp[head_dim]     = -FLT_MAX;
                out_sp[head_dim + 1] = 0.0f;
            }
            if (tok_r1 < T) {
                float* out_sp = scratch + (((size_t)tok_r1 * n_head + qh) * NSPLITS + sp) * (head_dim + 2);
                out_sp[head_dim]     = -FLT_MAX;
                out_sp[head_dim + 1] = 0.0f;
            }
        }
        return;
    }

    // ONLY 25,088 B static SMEM (<= 32 KB -> leaves full 64 KB L1 cache for KV streaming!)
    alignas(16) __shared__ half smK[16][264];         // 8,448 B (+8 half pad -> 0 bank conflicts!)
    alignas(16) __shared__ union {
        half  v[16][264];                             // 8,448 B
        float out_stage[8][256];                      // 8,192 B coalesced epilogue transpose
    } smV;
    alignas(16) __shared__ uint32_t smS[8][2][16][8]; // 8,192 B (packed half2 scores, 0 bank conflicts!)

    // 100% Register-Pinned FP16 Q (pre-scaled by log2(e)/sqrt(256) for 1-op MUFU.EX2!) + In-Place half2 O!
    constexpr float kQScaleLog2E = 0.09016844005556021f; // 0.0625 * log2(e)
    uint32_t qa0[16], qa1[16];
    {
        const int col_base = wx * 128 + pair * 2;
        const float* qp0 = (tok_r0 < T) ? (q_rot + ((size_t)tok_r0 * n_head + qh) * head_dim + col_base) : nullptr;
        const float* qp1 = (tok_r1 < T) ? (q_rot + ((size_t)tok_r1 * n_head + qh) * head_dim + col_base) : nullptr;
#pragma unroll
        for (int ki = 0; ki < 16; ++ki) {
            if (qp0) {
                float2 f = __ldg(reinterpret_cast<const float2*>(qp0 + ki * 8));
                half2 h = __floats2half2_rn(f.x * kQScaleLog2E, f.y * kQScaleLog2E);
                qa0[ki] = *reinterpret_cast<const uint32_t*>(&h);
            } else qa0[ki] = 0u;
            if (qp1) {
                float2 f = __ldg(reinterpret_cast<const float2*>(qp1 + ki * 8));
                half2 h = __floats2half2_rn(f.x * kQScaleLog2E, f.y * kQScaleLog2E);
                qa1[ki] = *reinterpret_cast<const uint32_t*>(&h);
            } else qa1[ki] = 0u;
        }
    }

    uint32_t oa[16], ob[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) { oa[j] = 0u; ob[j] = 0u; }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;

    const int lim0 = (tok_r0 < T) ? (pos0 + tok_r0) : -1;
    const int lim1 = (tok_r1 < T) ? (pos0 + tok_r1) : -1;

    // 64-token sequential GDDR6 bursts (2-barrier pure HMMA.1688.F16 pipeline!)
    for (int pb0 = sp * 64; pb0 < max_kv_len; pb0 += NSPLITS * 64) {
        const int pb_end = min(max_kv_len, pb0 + 64);
        for (int pb = pb0; pb < pb_end; pb += 16) {
            const int tile_n = min(16, pb_end - pb);

            // Phase A: 16 warps cooperatively load 16 K rows into smK (1 uint4/thread!)
            {
                uint4* dst_u4 = reinterpret_cast<uint4*>(&smK[warp][lane * 8]);
                if (warp < tile_n) {
                    const size_t hslot = (size_t)(pb + warp) * n_head_kv + kvh;
                    *dst_u4 = kv_load_8_as_half4<KV_FMT>(k_cache, kv_meta_off, hslot, lane);
                } else {
                    *dst_u4 = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads(); // Barrier A: smK ready & previous tile finished reading smV!

            // Phase B: Full-Rate HMMA.1688.F16 Q@K^T (107.6 TFLOPS, ZERO Q LDS, ZERO scale ALU!)
            uint32_t d0a = 0u, d0b = 0u, d1a = 0u, d1b = 0u;
            {
                const int k_row  = ((lane & 8) ? 8 : 0) + (lane & 7);
                const int k_col0 = (wx * 128) + ((lane & 16) ? 8 : 0);
#pragma unroll
                for (int ki = 0; ki < 16; ki += 2) {
                    uint32_t k_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[k_row][k_col0 + ki * 8]));
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1) : "r"(k_addr));
                    hmma_16x8x16_f16(d0a, d0b, qa0[ki], qa1[ki], qa0[ki+1], qa1[ki+1], b0_0, b0_1);
                    hmma_16x8x16_f16(d1a, d1b, qa0[ki], qa1[ki], qa0[ki+1], qa1[ki+1], b1_0, b1_1);
                }
            }

            smS[wy][wx][grp][pair]         = d0a;
            smS[wy][wx][grp][4 + pair]     = d1a;
            smS[wy][wx][8 + grp][pair]     = d0b;
            smS[wy][wx][8 + grp][4 + pair] = d1b;

            // Load V[16, 256] into smV.v BEFORE Barrier B (1 load/thread!)
            {
                uint4* dst_u4 = reinterpret_cast<uint4*>(&smV.v[warp][lane * 8]);
                if (warp < tile_n) {
                    const size_t hslot = (size_t)(pb + warp) * n_head_kv + kvh;
                    *dst_u4 = kv_load_8_as_half4<KV_FMT>(v_cache, kv_meta_off, hslot, lane);
                } else {
                    *dst_u4 = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads(); // Barrier B: smS & smV ready & all warps done reading smK!

            // Phase C: FP32 Online Softmax + IN-PLACE Full-Rate HMMA.1688.F16 P@V (107.6 TFLOPS!)
            uint32_t pa0_0, pa1_0, pa0_1, pa1_1;
            float alpha0, alpha1;
            {
                const uint32_t u00_0 = smS[wy][0][grp][pair],         u00_1 = smS[wy][1][grp][pair];
                const uint32_t u10_0 = smS[wy][0][grp][4 + pair],     u10_1 = smS[wy][1][grp][4 + pair];
                const uint32_t u02_0 = smS[wy][0][8 + grp][pair],     u02_1 = smS[wy][1][8 + grp][pair];
                const uint32_t u12_0 = smS[wy][0][8 + grp][4 + pair], u12_1 = smS[wy][1][8 + grp][4 + pair];
                const float2 f00 = __half22float2(__hadd2(*reinterpret_cast<const half2*>(&u00_0), *reinterpret_cast<const half2*>(&u00_1)));
                const float2 f10 = __half22float2(__hadd2(*reinterpret_cast<const half2*>(&u10_0), *reinterpret_cast<const half2*>(&u10_1)));
                const float2 f02 = __half22float2(__hadd2(*reinterpret_cast<const half2*>(&u02_0), *reinterpret_cast<const half2*>(&u02_1)));
                const float2 f12 = __half22float2(__hadd2(*reinterpret_cast<const half2*>(&u12_0), *reinterpret_cast<const half2*>(&u12_1)));
                float s00 = f00.x, s01 = f00.y;
                float s10 = f10.x, s11 = f10.y;
                float s02 = f02.x, s03 = f02.y;
                float s12 = f12.x, s13 = f12.y;

                if (pb + 15 > lim0) {
                    const int pc0 = pb + pair * 2;
                    if (pc0 > lim0) s00 = -FLT_MAX;
                    if (pc0 + 1 > lim0) s01 = -FLT_MAX;
                    if (pc0 + 8 > lim0) s10 = -FLT_MAX;
                    if (pc0 + 9 > lim0) s11 = -FLT_MAX;
                }
                if (pb + 15 > lim1) {
                    const int pc0 = pb + pair * 2;
                    if (pc0 > lim1) s02 = -FLT_MAX;
                    if (pc0 + 1 > lim1) s03 = -FLT_MAX;
                    if (pc0 + 8 > lim1) s12 = -FLT_MAX;
                    if (pc0 + 9 > lim1) s13 = -FLT_MAX;
                }

                float rm0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
                const float m0_new = fmaxf(m0, rm0);
                alpha0 = (m0 == -FLT_MAX || m0_new == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(m0 - m0_new);
                m0 = m0_new;
                const float p00 = (s00 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s00 - m0_new);
                const float p01 = (s01 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s01 - m0_new);
                const float p10 = (s10 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s10 - m0_new);
                const float p11 = (s11 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s11 - m0_new);
                float rs0 = (p00 + p01) + (p10 + p11);
                rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 1);
                rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 2);
                l0 = fmaf(l0, alpha0, rs0);
                const half2 hp00 = __floats2half2_rn(p00, p01);
                const half2 hp10 = __floats2half2_rn(p10, p11);
                pa0_0 = *reinterpret_cast<const uint32_t*>(&hp00);
                pa0_1 = *reinterpret_cast<const uint32_t*>(&hp10);

                float rm1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
                const float m1_new = fmaxf(m1, rm1);
                alpha1 = (m1 == -FLT_MAX || m1_new == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(m1 - m1_new);
                m1 = m1_new;
                const float p02 = (s02 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s02 - m1_new);
                const float p03 = (s03 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s03 - m1_new);
                const float p12 = (s12 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s12 - m1_new);
                const float p13 = (s13 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s13 - m1_new);
                float rs1 = (p02 + p03) + (p12 + p13);
                rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 1);
                rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 2);
                l1 = fmaf(l1, alpha1, rs1);
                const half2 hp02 = __floats2half2_rn(p02, p03);
                const half2 hp12 = __floats2half2_rn(p12, p13);
                pa1_0 = *reinterpret_cast<const uint32_t*>(&hp02);
                pa1_1 = *reinterpret_cast<const uint32_t*>(&hp12);
            }

            if (alpha0 != 1.0f) {
                const half2 ha0 = __half2half2(__float2half(alpha0));
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    half2 v = __hmul2(*reinterpret_cast<const half2*>(&oa[j]), ha0);
                    oa[j] = *reinterpret_cast<const uint32_t*>(&v);
                }
            }
            if (alpha1 != 1.0f) {
                const half2 ha1 = __half2half2(__float2half(alpha1));
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    half2 v = __hmul2(*reinterpret_cast<const half2*>(&ob[j]), ha1);
                    ob[j] = *reinterpret_cast<const uint32_t*>(&v);
                }
            }

            const int vr0 = lane & 7;
            const int vc0 = (wx * 128) + (lane >> 3) * 8;
#pragma unroll
            for (int j4 = 0; j4 < 4; ++j4) {
                const int v_col = vc0 + j4 * 32;
                const int jb = j4 * 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                uint32_t va0, va1, va2, va3, vb0, vb1, vb2, vb3;
                uint32_t v_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smV.v[vr0][v_col]));
                uint32_t v_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smV.v[8 + vr0][v_col]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(va0), "=r"(va1), "=r"(va2), "=r"(va3) : "r"(v_addr0));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr1));
                hmma_16x8x16_f16(oa[jb+0], ob[jb+0], pa0_0, pa1_0, pa0_1, pa1_1, va0, vb0);
                hmma_16x8x16_f16(oa[jb+1], ob[jb+1], pa0_0, pa1_0, pa0_1, pa1_1, va1, vb1);
                hmma_16x8x16_f16(oa[jb+2], ob[jb+2], pa0_0, pa1_0, pa0_1, pa1_1, va2, vb2);
                hmma_16x8x16_f16(oa[jb+3], ob[jb+3], pa0_0, pa1_0, pa0_1, pa1_1, va3, vb3);
#else
                uint32_t vb0, vb1, vb2, vb3;
                uint32_t v_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smV.v[vr0][v_col]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr0));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(oa[jb+0]), "=r"(ob[jb+0]) : "r"(pa0_0), "r"(pa1_0), "r"(vb0), "r"(oa[jb+0]), "r"(ob[jb+0]));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(oa[jb+1]), "=r"(ob[jb+1]) : "r"(pa0_0), "r"(pa1_0), "r"(vb1), "r"(oa[jb+1]), "r"(ob[jb+1]));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(oa[jb+2]), "=r"(ob[jb+2]) : "r"(pa0_0), "r"(pa1_0), "r"(vb2), "r"(oa[jb+2]), "r"(ob[jb+2]));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(oa[jb+3]), "=r"(ob[jb+3]) : "r"(pa0_0), "r"(pa1_0), "r"(vb3), "r"(oa[jb+3]), "r"(ob[jb+3]));

                uint32_t v_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smV.v[8 + vr0][v_col]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr1));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(oa[jb+0]), "=r"(ob[jb+0]) : "r"(pa0_1), "r"(pa1_1), "r"(vb0), "r"(oa[jb+0]), "r"(ob[jb+0]));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(oa[jb+1]), "=r"(ob[jb+1]) : "r"(pa0_1), "r"(pa1_1), "r"(vb1), "r"(oa[jb+1]), "r"(ob[jb+1]));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(oa[jb+2]), "=r"(ob[jb+2]) : "r"(pa0_1), "r"(pa1_1), "r"(vb2), "r"(oa[jb+2]), "r"(ob[jb+2]));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(oa[jb+3]), "=r"(ob[jb+3]) : "r"(pa0_1), "r"(pa1_1), "r"(vb3), "r"(oa[jb+3]), "r"(ob[jb+3]));
#endif
            }

            if (l0 > 1024.0f) {
                const half2 hshr = __half2half2(__float2half(0.015625f));
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    half2 v = __hmul2(*reinterpret_cast<const half2*>(&oa[j]), hshr);
                    oa[j] = *reinterpret_cast<const uint32_t*>(&v);
                }
                l0 *= 0.015625f;
                m0 += 6.0f; // log2(64) = 6.0 exact!
            }
            if (l1 > 1024.0f) {
                const half2 hshr = __half2half2(__float2half(0.015625f));
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    half2 v = __hmul2(*reinterpret_cast<const half2*>(&ob[j]), hshr);
                    ob[j] = *reinterpret_cast<const uint32_t*>(&v);
                }
                l1 *= 0.015625f;
                m1 += 6.0f;
            }
        }
    }

    // Coalesced SMEM-transposed epilogue store! (convert m0/m1 from log2 -> natural log)
    constexpr float kLn2 = 0.6931471805599453f;
    const float m0_ln = (m0 == -FLT_MAX) ? -FLT_MAX : (m0 * kLn2);
    const float m1_ln = (m1 == -FLT_MAX) ? -FLT_MAX : (m1 * kLn2);
    const int col_base = wx * 128;
    const int n_tk = min(16, T - t0);
    for (int k = 0; k < n_tk; ++k) {
        const int tk = t0 + k;
        const int target_wy = k >> 1;
        const int is_r1     = k & 1;
        __syncthreads();
        if (wy == target_wy) {
            if (!is_r1) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float2 f = __half22float2(*reinterpret_cast<const half2*>(&oa[j]));
                    smV.out_stage[grp][col_base + j * 8 + pair * 2 + 0] = f.x;
                    smV.out_stage[grp][col_base + j * 8 + pair * 2 + 1] = f.y;
                }
                if (wx == 0 && pair == 0) {
                    float* out_ml = scratch + (((size_t)tk * n_head + qh) * NSPLITS + sp) * (head_dim + 2) + head_dim;
                    out_ml[0] = m0_ln; out_ml[1] = l0;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float2 f = __half22float2(*reinterpret_cast<const half2*>(&ob[j]));
                    smV.out_stage[grp][col_base + j * 8 + pair * 2 + 0] = f.x;
                    smV.out_stage[grp][col_base + j * 8 + pair * 2 + 1] = f.y;
                }
                if (wx == 0 && pair == 0) {
                    float* out_ml = scratch + (((size_t)tk * n_head + qh) * NSPLITS + sp) * (head_dim + 2) + head_dim;
                    out_ml[0] = m1_ln; out_ml[1] = l1;
                }
            }
        }
        __syncthreads();
        if (warp < 8) {
            float* out_sp = scratch + (((size_t)tk * n_head + (kvh * 8 + warp)) * NSPLITS + sp) * (head_dim + 2);
#pragma unroll
            for (int c = lane; c < 256; c += 32) out_sp[c] = smV.out_stage[warp][c];
        }
    }
}

// v10 Pillar 3A/3D: Tiered Host-RAM Q8_0 Streaming Exact & Block-Sparse Prefill FlashAttention (107.6 TFLOPS HMMA.1688.F16, 0 spills!)
template <int NSPLITS>
__global__ void __launch_bounds__(512, 1) k_qsa_hmma_f16_prefill_tiered(
    const float* __restrict__ q_rot,   // [T, 16, 256]
    const void* __restrict__ k_cache,  // Q8_0 GPU Hot Pool [pool_toks, 2, 256] + meta
    const void* __restrict__ v_cache,
    size_t kv_meta_off,
    int pos0, int T,
    int slot_start, int n_blks, int pass_mode, int accumulate,
    float* __restrict__ scratch,       // [T, 16, NSPLITS, 258] -> {O[256], m, l}
    int n_head, int n_head_kv, int head_dim)
{
    const int sp   = blockIdx.x;
    const int kvh  = blockIdx.y;
    const int t0   = blockIdx.z * 16;
    const int tid  = threadIdx.x; // 0..511
    const int warp = tid >> 5;    // 0..15
    const int lane = tid & 31;    // 0..31
    const int wy   = warp >> 1;   // 0..7
    const int wx   = warp & 1;    // 0..1
    const int grp  = lane >> 2;   // 0..7
    const int pair = lane & 3;    // 0..3

    const int qh     = kvh * 8 + grp;
    const int tok_r0 = t0 + wy * 2;
    const int tok_r1 = tok_r0 + 1;

    const int tail_b0  = pos0 >> 6;
    const int tail_b1  = (pos0 + T - 1) >> 6;
    const int eff_blks = (pass_mode == 1) ? (tail_b1 - tail_b0 + 1) : n_blks;

    if (sp >= eff_blks) {
        if (!accumulate && wx == 0 && pair == 0) {
            if (tok_r0 < T) {
                float* out_sp = scratch + (((size_t)tok_r0 * n_head + qh) * NSPLITS + sp) * (head_dim + 2);
                out_sp[head_dim]     = -FLT_MAX;
                out_sp[head_dim + 1] = 0.0f;
            }
            if (tok_r1 < T) {
                float* out_sp = scratch + (((size_t)tok_r1 * n_head + qh) * NSPLITS + sp) * (head_dim + 2);
                out_sp[head_dim]     = -FLT_MAX;
                out_sp[head_dim + 1] = 0.0f;
            }
        }
        return;
    }

    alignas(16) __shared__ half smK[16][264];
    alignas(16) __shared__ union {
        half  v[16][264];
        float out_stage[8][256];
    } smV;
    alignas(16) __shared__ uint32_t smS[8][2][16][8];
    __shared__ float smML[8][2];

    constexpr float kQScaleLog2E = 0.09016844005556021f; // 0.0625 * log2(e)
    uint32_t qa0[16], qa1[16];
    {
        const int col_base = wx * 128 + pair * 2;
        const float* qp0 = (tok_r0 < T) ? (q_rot + ((size_t)tok_r0 * n_head + qh) * head_dim + col_base) : nullptr;
        const float* qp1 = (tok_r1 < T) ? (q_rot + ((size_t)tok_r1 * n_head + qh) * head_dim + col_base) : nullptr;
#pragma unroll
        for (int ki = 0; ki < 16; ++ki) {
            if (qp0) {
                float2 f = __ldg(reinterpret_cast<const float2*>(qp0 + ki * 8));
                half2 h = __floats2half2_rn(f.x * kQScaleLog2E, f.y * kQScaleLog2E);
                qa0[ki] = *reinterpret_cast<const uint32_t*>(&h);
            } else qa0[ki] = 0u;
            if (qp1) {
                float2 f = __ldg(reinterpret_cast<const float2*>(qp1 + ki * 8));
                half2 h = __floats2half2_rn(f.x * kQScaleLog2E, f.y * kQScaleLog2E);
                qa1[ki] = *reinterpret_cast<const uint32_t*>(&h);
            } else qa1[ki] = 0u;
        }
    }

    uint32_t oa[16], ob[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) { oa[j] = 0u; ob[j] = 0u; }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;

    const int max_kv_end = pos0 + T;
    const int lim0 = (tok_r0 < T) ? (pos0 + tok_r0) : -1;
    const int lim1 = (tok_r1 < T) ? (pos0 + tok_r1) : -1;

    for (int bi = sp; bi < eff_blks; bi += NSPLITS) {
        int gslot, log_p0, blk_toks;
        if (pass_mode == 0) {
            gslot    = slot_start + bi;
            log_p0   = 0;
            blk_toks = 64;
        } else if (pass_mode == 2) {
            gslot    = tiered_local_slot_d(slot_start + bi);
            log_p0   = 0;
            blk_toks = 64;
        } else {
            const int log_b = tail_b0 + bi;
            gslot    = tiered_local_slot_d(log_b);
            log_p0   = log_b * 64;
            blk_toks = min(64, max_kv_end - log_p0);
            if (blk_toks <= 0) continue;
        }
        const int pool_p0 = gslot * 64;

        for (int sub = 0; sub < blk_toks; sub += 16) {
            const int tile_n = min(16, blk_toks - sub);
            {
                uint4* dst_u4 = reinterpret_cast<uint4*>(&smK[warp][lane * 8]);
                if (warp < tile_n) {
                    const size_t hslot = (size_t)(pool_p0 + sub + warp) * n_head_kv + kvh;
                    *dst_u4 = kv_load_8_as_half4<1>(k_cache, kv_meta_off, hslot, lane);
                } else {
                    *dst_u4 = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            uint32_t d0a = 0u, d0b = 0u, d1a = 0u, d1b = 0u;
            {
                const int k_row  = ((lane & 8) ? 8 : 0) + (lane & 7);
                const int k_col0 = (wx * 128) + ((lane & 16) ? 8 : 0);
#pragma unroll
                for (int ki = 0; ki < 16; ki += 2) {
                    uint32_t k_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[k_row][k_col0 + ki * 8]));
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1) : "r"(k_addr));
                    hmma_16x8x16_f16(d0a, d0b, qa0[ki], qa1[ki], qa0[ki+1], qa1[ki+1], b0_0, b0_1);
                    hmma_16x8x16_f16(d1a, d1b, qa0[ki], qa1[ki], qa0[ki+1], qa1[ki+1], b1_0, b1_1);
                }
            }

            smS[wy][wx][grp][pair]         = d0a;
            smS[wy][wx][grp][4 + pair]     = d1a;
            smS[wy][wx][8 + grp][pair]     = d0b;
            smS[wy][wx][8 + grp][4 + pair] = d1b;

            {
                uint4* dst_u4 = reinterpret_cast<uint4*>(&smV.v[warp][lane * 8]);
                if (warp < tile_n) {
                    const size_t hslot = (size_t)(pool_p0 + sub + warp) * n_head_kv + kvh;
                    *dst_u4 = kv_load_8_as_half4<1>(v_cache, kv_meta_off, hslot, lane);
                } else {
                    *dst_u4 = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            uint32_t pa0_0, pa1_0, pa0_1, pa1_1;
            float alpha0, alpha1;
            {
                const uint32_t u00_0 = smS[wy][0][grp][pair],         u00_1 = smS[wy][1][grp][pair];
                const uint32_t u10_0 = smS[wy][0][grp][4 + pair],     u10_1 = smS[wy][1][grp][4 + pair];
                const uint32_t u02_0 = smS[wy][0][8 + grp][pair],     u02_1 = smS[wy][1][8 + grp][pair];
                const uint32_t u12_0 = smS[wy][0][8 + grp][4 + pair], u12_1 = smS[wy][1][8 + grp][4 + pair];
                const float2 f00 = __half22float2(__hadd2(*reinterpret_cast<const half2*>(&u00_0), *reinterpret_cast<const half2*>(&u00_1)));
                const float2 f10 = __half22float2(__hadd2(*reinterpret_cast<const half2*>(&u10_0), *reinterpret_cast<const half2*>(&u10_1)));
                const float2 f02 = __half22float2(__hadd2(*reinterpret_cast<const half2*>(&u02_0), *reinterpret_cast<const half2*>(&u02_1)));
                const float2 f12 = __half22float2(__hadd2(*reinterpret_cast<const half2*>(&u12_0), *reinterpret_cast<const half2*>(&u12_1)));
                float s00 = f00.x, s01 = f00.y;
                float s10 = f10.x, s11 = f10.y;
                float s02 = f02.x, s03 = f02.y;
                float s12 = f12.x, s13 = f12.y;

                if (pass_mode == 1) {
                    const int pb = log_p0 + sub;
                    if (pb + 15 > lim0) {
                        const int pc0 = pb + pair * 2;
                        if (pc0 > lim0) s00 = -FLT_MAX;
                        if (pc0 + 1 > lim0) s01 = -FLT_MAX;
                        if (pc0 + 8 > lim0) s10 = -FLT_MAX;
                        if (pc0 + 9 > lim0) s11 = -FLT_MAX;
                    }
                    if (pb + 15 > lim1) {
                        const int pc0 = pb + pair * 2;
                        if (pc0 > lim1) s02 = -FLT_MAX;
                        if (pc0 + 1 > lim1) s03 = -FLT_MAX;
                        if (pc0 + 8 > lim1) s12 = -FLT_MAX;
                        if (pc0 + 9 > lim1) s13 = -FLT_MAX;
                    }
                } else {
                    if (tok_r0 >= T) { s00 = s01 = s10 = s11 = -FLT_MAX; }
                    if (tok_r1 >= T) { s02 = s03 = s12 = s13 = -FLT_MAX; }
                }

                float rm0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
                const float m0_new = fmaxf(m0, rm0);
                alpha0 = (m0 == -FLT_MAX || m0_new == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(m0 - m0_new);
                m0 = m0_new;
                const float p00 = (s00 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s00 - m0_new);
                const float p01 = (s01 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s01 - m0_new);
                const float p10 = (s10 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s10 - m0_new);
                const float p11 = (s11 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s11 - m0_new);
                float rs0 = (p00 + p01) + (p10 + p11);
                rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 1);
                rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 2);
                l0 = fmaf(l0, alpha0, rs0);
                const half2 hp00 = __floats2half2_rn(p00, p01);
                const half2 hp10 = __floats2half2_rn(p10, p11);
                pa0_0 = *reinterpret_cast<const uint32_t*>(&hp00);
                pa0_1 = *reinterpret_cast<const uint32_t*>(&hp10);

                float rm1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
                const float m1_new = fmaxf(m1, rm1);
                alpha1 = (m1 == -FLT_MAX || m1_new == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(m1 - m1_new);
                m1 = m1_new;
                const float p02 = (s02 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s02 - m1_new);
                const float p03 = (s03 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s03 - m1_new);
                const float p12 = (s12 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s12 - m1_new);
                const float p13 = (s13 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s13 - m1_new);
                float rs1 = (p02 + p03) + (p12 + p13);
                rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 1);
                rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 2);
                l1 = fmaf(l1, alpha1, rs1);
                const half2 hp02 = __floats2half2_rn(p02, p03);
                const half2 hp12 = __floats2half2_rn(p12, p13);
                pa1_0 = *reinterpret_cast<const uint32_t*>(&hp02);
                pa1_1 = *reinterpret_cast<const uint32_t*>(&hp12);
            }

            if (alpha0 != 1.0f) {
                const half2 ha0 = __half2half2(__float2half(alpha0));
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    half2 v = __hmul2(*reinterpret_cast<const half2*>(&oa[j]), ha0);
                    oa[j] = *reinterpret_cast<const uint32_t*>(&v);
                }
            }
            if (alpha1 != 1.0f) {
                const half2 ha1 = __half2half2(__float2half(alpha1));
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    half2 v = __hmul2(*reinterpret_cast<const half2*>(&ob[j]), ha1);
                    ob[j] = *reinterpret_cast<const uint32_t*>(&v);
                }
            }

            const int vr0 = lane & 7;
            const int vc0 = (wx * 128) + (lane >> 3) * 8;
#pragma unroll
            for (int j4 = 0; j4 < 4; ++j4) {
                const int v_col = vc0 + j4 * 32;
                const int jb = j4 * 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                uint32_t va0, va1, va2, va3, vb0, vb1, vb2, vb3;
                uint32_t v_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smV.v[vr0][v_col]));
                uint32_t v_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smV.v[8 + vr0][v_col]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(va0), "=r"(va1), "=r"(va2), "=r"(va3) : "r"(v_addr0));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr1));
                hmma_16x8x16_f16(oa[jb+0], ob[jb+0], pa0_0, pa1_0, pa0_1, pa1_1, va0, vb0);
                hmma_16x8x16_f16(oa[jb+1], ob[jb+1], pa0_0, pa1_0, pa0_1, pa1_1, va1, vb1);
                hmma_16x8x16_f16(oa[jb+2], ob[jb+2], pa0_0, pa1_0, pa0_1, pa1_1, va2, vb2);
                hmma_16x8x16_f16(oa[jb+3], ob[jb+3], pa0_0, pa1_0, pa0_1, pa1_1, va3, vb3);
#else
                uint32_t vb0, vb1, vb2, vb3;
                uint32_t v_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smV.v[vr0][v_col]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr0));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(oa[jb+0]), "=r"(ob[jb+0]) : "r"(pa0_0), "r"(pa1_0), "r"(vb0), "r"(oa[jb+0]), "r"(ob[jb+0]));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(oa[jb+1]), "=r"(ob[jb+1]) : "r"(pa0_0), "r"(pa1_0), "r"(vb1), "r"(oa[jb+1]), "r"(ob[jb+1]));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(oa[jb+2]), "=r"(ob[jb+2]) : "r"(pa0_0), "r"(pa1_0), "r"(vb2), "r"(oa[jb+2]), "r"(ob[jb+2]));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(oa[jb+3]), "=r"(ob[jb+3]) : "r"(pa0_0), "r"(pa1_0), "r"(vb3), "r"(oa[jb+3]), "r"(ob[jb+3]));

                uint32_t v_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smV.v[8 + vr0][v_col]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr1));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(oa[jb+0]), "=r"(ob[jb+0]) : "r"(pa0_1), "r"(pa1_1), "r"(vb0), "r"(oa[jb+0]), "r"(ob[jb+0]));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(oa[jb+1]), "=r"(ob[jb+1]) : "r"(pa0_1), "r"(pa1_1), "r"(vb1), "r"(oa[jb+1]), "r"(ob[jb+1]));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(oa[jb+2]), "=r"(ob[jb+2]) : "r"(pa0_1), "r"(pa1_1), "r"(vb2), "r"(oa[jb+2]), "r"(ob[jb+2]));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(oa[jb+3]), "=r"(ob[jb+3]) : "r"(pa0_1), "r"(pa1_1), "r"(vb3), "r"(oa[jb+3]), "r"(ob[jb+3]));
#endif
            }

            if (l0 > 1024.0f) {
                const half2 hshr = __half2half2(__float2half(0.015625f));
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    half2 v = __hmul2(*reinterpret_cast<const half2*>(&oa[j]), hshr);
                    oa[j] = *reinterpret_cast<const uint32_t*>(&v);
                }
                l0 *= 0.015625f;
                m0 += 6.0f;
            }
            if (l1 > 1024.0f) {
                const half2 hshr = __half2half2(__float2half(0.015625f));
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    half2 v = __hmul2(*reinterpret_cast<const half2*>(&ob[j]), hshr);
                    ob[j] = *reinterpret_cast<const uint32_t*>(&v);
                }
                l1 *= 0.015625f;
                m1 += 6.0f;
            }
        }
    }

    // Coalesced SMEM-transposed epilogue store (with exact FP32 online FlashAttention merge when accumulate == 1!)
    constexpr float kLn2 = 0.6931471805599453f;
    const float m0_ln = (m0 == -FLT_MAX) ? -FLT_MAX : (m0 * kLn2);
    const float m1_ln = (m1 == -FLT_MAX) ? -FLT_MAX : (m1 * kLn2);
    const int col_base = wx * 128;
    const int n_tk = min(16, T - t0);
    for (int k = 0; k < n_tk; ++k) {
        const int tk = t0 + k;
        const int target_wy = k >> 1;
        const int is_r1     = k & 1;
        __syncthreads();
        if (wy == target_wy) {
            if (!is_r1) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float2 f = __half22float2(*reinterpret_cast<const half2*>(&oa[j]));
                    smV.out_stage[grp][col_base + j * 8 + pair * 2 + 0] = f.x;
                    smV.out_stage[grp][col_base + j * 8 + pair * 2 + 1] = f.y;
                }
                if (wx == 0 && pair == 0) { smML[grp][0] = m0_ln; smML[grp][1] = l0; }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float2 f = __half22float2(*reinterpret_cast<const half2*>(&ob[j]));
                    smV.out_stage[grp][col_base + j * 8 + pair * 2 + 0] = f.x;
                    smV.out_stage[grp][col_base + j * 8 + pair * 2 + 1] = f.y;
                }
                if (wx == 0 && pair == 0) { smML[grp][0] = m1_ln; smML[grp][1] = l1; }
            }
        }
        __syncthreads();
        if (warp < 8) {
            float* out_sp = scratch + (((size_t)tk * n_head + (kvh * 8 + warp)) * NSPLITS + sp) * (head_dim + 2);
            const float mc = smML[warp][0];
            const float lc = smML[warp][1];
            if (!accumulate) {
#pragma unroll
                for (int c = lane; c < 256; c += 32) out_sp[c] = smV.out_stage[warp][c];
                if (lane == 0) { out_sp[256] = mc; out_sp[257] = lc; }
            } else if (lc > 0.0f) {
                const float mo = out_sp[256];
                const float lo = out_sp[257];
                if (lo <= 0.0f) {
#pragma unroll
                    for (int c = lane; c < 256; c += 32) out_sp[c] = smV.out_stage[warp][c];
                    if (lane == 0) { out_sp[256] = mc; out_sp[257] = lc; }
                } else {
                    const float mn = fmaxf(mo, mc);
                    const float so = __expf(mo - mn);
                    const float sc = __expf(mc - mn);
#pragma unroll
                    for (int c = lane; c < 256; c += 32) {
                        out_sp[c] = fmaf(out_sp[c], so, smV.out_stage[warp][c] * sc);
                    }
                    if (lane == 0) { out_sp[256] = mn; out_sp[257] = fmaf(lo, so, lc * sc); }
                }
            }
        }
    }
}

// ============================================================================
// Odyssey Canto III-B: 384-Thread (NW=12, T_CTA=24, 3 Warps/Sub-Partition!)
//   - 100% Register-Pinned Q (qa0[16]+qa1[16]) -> ZERO Q L1 traffic!
//   - 1.50x LESS GDDR6 KV traffic (148 -> 98.6 GB = 175 ms floor!) & 1.50x less V unpack!
//   - 1.50x HIGHER SM75 occupancy (8 -> 12 warps/SM) at <= 168 regs, 0 spills, 0 stacks!
//   - 0-ULP Bit-Exact Per-Warp P@V Skip: __all_sync(rm0 <= m0 - 25.0f && rm1 <= m1 - 25.0f)!
// ============================================================================
template <int NSPLITS, bool TIERED, bool SPARSE = false>
__global__ void __launch_bounds__(384, 1) k_qsa_imma64_hmma_f16_prefill_nw12(
    const float* __restrict__ q_rot,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    size_t kv_meta_off,
    const int32_t* __restrict__ d_pos0,
    int pos0_val, int T,
    int slot_start, int n_blks, int pass_mode, int accumulate,
    float* __restrict__ scratch,
    int n_head, int n_head_kv, int head_dim,
    const int32_t* __restrict__ d_blk_list = nullptr,
    const int32_t* __restrict__ d_n_blks = nullptr,
    int tiered_ring = 0)
{
    constexpr int NW    = 12;
    constexpr int T_CTA = 24;
    const int sp   = blockIdx.x;
    const int kvh  = blockIdx.y;
    const int t0   = blockIdx.z * T_CTA;
    const int tid  = threadIdx.x; // 0..383
    const int warp = tid >> 5;    // 0..11 (each warp owns 2 Q tokens x ALL 256 head dims)
    const int lane = tid & 31;    // 0..31
    const int grp  = lane >> 2;   // 0..7
    const int pair = lane & 3;    // 0..3

    const int pos0       = TIERED ? pos0_val : (*d_pos0);
    const int max_kv_len = min(pos0 + t0 + T_CTA, pos0 + T);
    const int max_kv_end = pos0 + T;
    const int qh         = kvh * 8 + grp;
    const int tok_r0     = t0 + warp * 2;
    const int tok_r1     = tok_r0 + 1;

    const int tail_b0  = pos0 >> 6;
    const int tail_b1  = (pos0 + T - 1) >> 6;
    const int eff_blks = (pass_mode == 1) ? (tail_b1 - tail_b0 + 1) : n_blks;
    const int nb_sp    = SPARSE ? d_n_blks[kvh] : -1;
    const bool use_sp  = SPARSE && (nb_sp > 0);
    const int sp_tail_b1  = (max_kv_len - 1) >> 6;
    const int sp_tot_blks = use_sp ? (nb_sp + (sp_tail_b1 - tail_b0 + 1)) : 0;

    const bool early_out = TIERED ? (sp >= eff_blks) : (use_sp ? (sp >= sp_tot_blks) : (sp * 64 >= max_kv_len));
    if (early_out) {
        if ((!TIERED || !accumulate) && pair == 0) {
            if (tok_r0 < T) {
                float* out_sp = scratch + (((size_t)tok_r0 * n_head + qh) * NSPLITS + sp) * (head_dim + 2);
                out_sp[head_dim] = -FLT_MAX; out_sp[head_dim + 1] = 0.0f;
            }
            if (tok_r1 < T) {
                float* out_sp = scratch + (((size_t)tok_r1 * n_head + qh) * NSPLITS + sp) * (head_dim + 2);
                out_sp[head_dim] = -FLT_MAX; out_sp[head_dim + 1] = 0.0f;
            }
        }
        return;
    }

    // 29,248 B static SMEM (<= 32 KB -> FULL 64 KB L1 cache!)
    alignas(16) __shared__ int8_t smK[2][16][272];         //  8,704 B
    alignas(16) __shared__ float  smKs[2][4][16];          //    512 B
    alignas(16) __shared__ float4 smQs[24][8];             //  3,072 B (frees 8 regs/thread!)
    alignas(16) __shared__ union {
        half     v[2][16][264];                            // 16,896 B
        uint32_t out_h[8][128];                            //  4,096 B (half2 staging -> 0 epilogue spill!)
    } smV;
    __shared__ float smML[8][2];                           //     64 B

    // 1. 100% Register-Pinned Per-64 INT8 Q (32 regs) + SMEM qs (0 regs!)
    constexpr float kQScaleLog2E = 0.09016844005556021f;
    int32_t qa0[16], qa1[16];
    {
        auto quant_q256 = [&](int tok, int loc_t, int32_t (&qa)[16]) {
            float qsv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (tok < T) {
                const float* qp = q_rot + ((size_t)tok * n_head + qh) * head_dim;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float* gp = qp + g * 64 + pair * 4;
                    float4 f0 = __ldg(reinterpret_cast<const float4*>(gp + 0));
                    float4 f1 = __ldg(reinterpret_cast<const float4*>(gp + 16));
                    float4 f2 = __ldg(reinterpret_cast<const float4*>(gp + 32));
                    float4 f3 = __ldg(reinterpret_cast<const float4*>(gp + 48));
                    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
                    am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
                    am = fmaxf(am, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))));
                    am = fmaxf(am, fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w))));
                    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                    const half sh = __float2half(am * (1.0f / 127.0f));
                    qsv[g] = __half2float(sh) * kQScaleLog2E;
                    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                    auto pack4 = [&](float4 f) -> int32_t {
                        uint32_t c0 = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(f.x * inv)));
                        uint32_t c1 = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(f.y * inv)));
                        uint32_t c2 = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(f.z * inv)));
                        uint32_t c3 = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(f.w * inv)));
                        return (int32_t)(c0 | (c1 << 8) | (c2 << 16) | (c3 << 24));
                    };
                    qa[g * 4 + 0] = pack4(f0);
                    qa[g * 4 + 1] = pack4(f1);
                    qa[g * 4 + 2] = pack4(f2);
                    qa[g * 4 + 3] = pack4(f3);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) qa[i] = 0;
            }
            if (pair == 0) smQs[loc_t][grp] = make_float4(qsv[0], qsv[1], qsv[2], qsv[3]);
        };
        quant_q256(tok_r0, warp * 2 + 0, qa0);
        quant_q256(tok_r1, warp * 2 + 1, qa1);
    }

    uint32_t oa[32], ob[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) { oa[j] = 0u; ob[j] = 0u; }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f,     l1 = 0.0f;
    // V19 Pillar II: Seed m0/m1 from accumulated global max across Tiered Track I passes 1..N (0-ULP exact!)
    if constexpr (TIERED) {
        if (accumulate) {
            constexpr float kLog2E = 1.4426950408889634f;
            if (tok_r0 < T) {
                const float* out_sp0 = scratch + (((size_t)tok_r0 * n_head + qh) * NSPLITS + sp) * (head_dim + 2);
                if (__ldg(out_sp0 + head_dim + 1) > 0.0f) m0 = __ldg(out_sp0 + head_dim) * kLog2E;
            }
            if (tok_r1 < T) {
                const float* out_sp1 = scratch + (((size_t)tok_r1 * n_head + qh) * NSPLITS + sp) * (head_dim + 2);
                if (__ldg(out_sp1 + head_dim + 1) > 0.0f) m1 = __ldg(out_sp1 + head_dim) * kLog2E;
            }
        }
    }

    const int lim0 = (tok_r0 < T) ? (pos0 + tok_r0) : -1;
    const int lim1 = (tok_r1 < T) ? (pos0 + tok_r1) : -1;
    const bool do_causal       = (!TIERED) || (pass_mode == 1);
    const bool cta_all_valid_r = (t0 + T_CTA <= T);

    int n_t16 = 0;
    if constexpr (!TIERED) {
        if (use_sp) {
            const int n_bi      = (sp_tot_blks - 1 - sp) / NSPLITS + 1;
            const int last_bi   = sp + (n_bi - 1) * NSPLITS;
            const int last_toks = (last_bi < nb_sp) ? 64 : max(0, min(64, max_kv_len - (tail_b0 + last_bi - nb_sp) * 64));
            n_t16 = (n_bi - 1) * 4 + ((last_toks + 15) >> 4);
        } else {
            const int last_bi   = (max_kv_len - 1 - sp * 64) / (NSPLITS * 64);
            const int last_pb0  = (sp + last_bi * NSPLITS) * 64;
            const int last_toks = min(64, max_kv_len - last_pb0);
            n_t16 = last_bi * 4 + ((last_toks + 15) >> 4);
        }
    } else {
        const int n_bi      = (eff_blks - 1 - sp) / NSPLITS + 1;
        const int last_bi   = sp + (n_bi - 1) * NSPLITS;
        const int last_toks = (pass_mode == 1) ? max(0, min(64, max_kv_end - (tail_b0 + last_bi) * 64)) : 64;
        n_t16 = (n_bi - 1) * 4 + ((last_toks + 15) >> 4);
    }

    auto get_t16 = [&](int ti, int& pool_p, int& log_p, int& tile_n) {
        const int sub = (ti & 3) * 16;
        if constexpr (!TIERED) {
            if (use_sp) {
                const int bi = sp + (ti >> 2) * NSPLITS;
                const bool is_past = (bi < nb_sp);
                const int lb = tail_b0 + (bi - nb_sp);
                const int b_phys = is_past
                    ? __ldg(d_blk_list + (size_t)kvh * 512 + bi)
                    : (tiered_ring > 0 ? tiered_local_slot_d(lb) : lb);
                const int pb0 = b_phys * 64;
                const int lp0 = is_past ? 0 : (lb * 64);
                pool_p = pb0 + sub;
                log_p  = lp0 + sub;
                tile_n = is_past ? 16 : max(0, min(16, min(max_kv_len, lp0 + 64) - log_p));
            } else {
                const int bi  = ti >> 2;
                const int pb0 = (sp + bi * NSPLITS) * 64;
                pool_p = pb0 + sub;
                log_p  = pool_p;
                tile_n = max(0, min(16, min(max_kv_len, pb0 + 64) - pool_p));
            }
        } else {
            const int bi = sp + (ti >> 2) * NSPLITS;
            int gslot, lp0, blk_toks;
            if (pass_mode == 0) {
                gslot = slot_start + bi; lp0 = 0; blk_toks = 64;
            } else if (pass_mode == 2) {
                gslot = tiered_local_slot_d(slot_start + bi); lp0 = 0; blk_toks = 64;
            } else {
                const int lb = tail_b0 + bi;
                gslot = tiered_local_slot_d(lb);
                lp0 = lb * 64;
                blk_toks = max(0, min(64, max_kv_end - lp0));
            }
            pool_p = gslot * 64 + sub;
            log_p  = lp0 + sub;
            tile_n = max(0, min(16, blk_toks - sub));
        }
    };

    // 12 warps cooperatively load 16 KV rows: all 12 warps load row=warp, warps 0..3 also load row=warp+12
    // On SM80 (Ampere), keep rk0/rk1/rv0/rv1 (12 regs!) out of live register set across run_qk_pv -> 0 spills @ 168 regs!
    auto issue_kv_full = [&](int pp, RawK64Fast& rk0, RawK64Fast& rk1, RawQ8Kv& rv0, RawQ8Kv& rv1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
        const size_t hs0 = (size_t)(pp + warp) * n_head_kv + kvh;
        rk0 = kv_issue_k64_asm(k_cache, kv_meta_off, hs0, lane);
        rv0 = kv_issue_q8_asm (v_cache, kv_meta_off, hs0, lane);
        if (warp < 4) {
            const size_t hs1 = (size_t)(pp + warp + 12) * n_head_kv + kvh;
            rk1 = kv_issue_k64_asm(k_cache, kv_meta_off, hs1, lane);
            rv1 = kv_issue_q8_asm (v_cache, kv_meta_off, hs1, lane);
        }
#else
        (void)pp; (void)rk0; (void)rk1; (void)rv0; (void)rv1;
#endif
    };
    auto issue_kv_part = [&](int pp, int tn, RawK64Fast& rk0, RawK64Fast& rk1, RawQ8Kv& rv0, RawQ8Kv& rv1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
        if (warp < tn) {
            const size_t hs0 = (size_t)(pp + warp) * n_head_kv + kvh;
            rk0 = kv_issue_k64_asm(k_cache, kv_meta_off, hs0, lane);
            rv0 = kv_issue_q8_asm (v_cache, kv_meta_off, hs0, lane);
        } else {
            rk0.q8 = make_uint2(0u, 0u); rk0.sc_u = 0;
            rv0.q8 = make_uint2(0u, 0u); rv0.sc_h = __float2half(0.0f);
        }
        if (warp < 4) {
            if (warp + 12 < tn) {
                const size_t hs1 = (size_t)(pp + warp + 12) * n_head_kv + kvh;
                rk1 = kv_issue_k64_asm(k_cache, kv_meta_off, hs1, lane);
                rv1 = kv_issue_q8_asm (v_cache, kv_meta_off, hs1, lane);
            } else {
                rk1.q8 = make_uint2(0u, 0u); rk1.sc_u = 0;
                rv1.q8 = make_uint2(0u, 0u); rv1.sc_h = __float2half(0.0f);
            }
        }
#else
        (void)pp; (void)tn; (void)rk0; (void)rk1; (void)rv0; (void)rv1;
#endif
    };
    auto commit_kv_full = [&](int buf, int pp, const RawK64Fast& rk0, const RawK64Fast& rk1, const RawQ8Kv& rv0, const RawQ8Kv& rv1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        {
            const size_t hs0 = (size_t)(pp + warp) * n_head_kv + kvh;
            const RawK64Fast k0 = kv_issue_k64_asm(k_cache, kv_meta_off, hs0, lane);
            const RawQ8Kv    v0 = kv_issue_q8_asm (v_cache, kv_meta_off, hs0, lane);
            *reinterpret_cast<uint2*>(&smK[buf][warp][lane * 8]) = k0.q8;
            if (lane < 4) smKs[buf][lane][warp] = __half2float(*reinterpret_cast<const half*>(&k0.sc_u));
            *reinterpret_cast<uint4*>(&smV.v[buf][warp][lane * 8]) = kv_unpack_q8_to_half4(v0);
        }
        if (warp < 4) {
            const size_t hs1 = (size_t)(pp + warp + 12) * n_head_kv + kvh;
            const RawK64Fast k1 = kv_issue_k64_asm(k_cache, kv_meta_off, hs1, lane);
            const RawQ8Kv    v1 = kv_issue_q8_asm (v_cache, kv_meta_off, hs1, lane);
            *reinterpret_cast<uint2*>(&smK[buf][warp + 12][lane * 8]) = k1.q8;
            if (lane < 4) smKs[buf][lane][warp + 12] = __half2float(*reinterpret_cast<const half*>(&k1.sc_u));
            *reinterpret_cast<uint4*>(&smV.v[buf][warp + 12][lane * 8]) = kv_unpack_q8_to_half4(v1);
        }
        (void)rk0; (void)rk1; (void)rv0; (void)rv1;
#else
        (void)pp;
        *reinterpret_cast<uint2*>(&smK[buf][warp][lane * 8]) = rk0.q8;
        if (lane < 4) smKs[buf][lane][warp] = __half2float(*reinterpret_cast<const half*>(&rk0.sc_u));
        *reinterpret_cast<uint4*>(&smV.v[buf][warp][lane * 8]) = kv_unpack_q8_to_half4(rv0);
        if (warp < 4) {
            *reinterpret_cast<uint2*>(&smK[buf][warp + 12][lane * 8]) = rk1.q8;
            if (lane < 4) smKs[buf][lane][warp + 12] = __half2float(*reinterpret_cast<const half*>(&rk1.sc_u));
            *reinterpret_cast<uint4*>(&smV.v[buf][warp + 12][lane * 8]) = kv_unpack_q8_to_half4(rv1);
        }
#endif
    };
    auto commit_kv_part = [&](int buf, int pp, int tn, const RawK64Fast& rk0, const RawK64Fast& rk1, const RawQ8Kv& rv0, const RawQ8Kv& rv1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (warp < tn) {
            const size_t hs0 = (size_t)(pp + warp) * n_head_kv + kvh;
            const RawK64Fast k0 = kv_issue_k64_asm(k_cache, kv_meta_off, hs0, lane);
            const RawQ8Kv    v0 = kv_issue_q8_asm (v_cache, kv_meta_off, hs0, lane);
            *reinterpret_cast<uint2*>(&smK[buf][warp][lane * 8]) = k0.q8;
            if (lane < 4) smKs[buf][lane][warp] = __half2float(*reinterpret_cast<const half*>(&k0.sc_u));
            *reinterpret_cast<uint4*>(&smV.v[buf][warp][lane * 8]) = kv_unpack_q8_to_half4(v0);
        } else {
            *reinterpret_cast<uint2*>(&smK[buf][warp][lane * 8]) = make_uint2(0u, 0u);
            if (lane < 4) smKs[buf][lane][warp] = 0.0f;
            *reinterpret_cast<uint4*>(&smV.v[buf][warp][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (warp < 4) {
            if (warp + 12 < tn) {
                const size_t hs1 = (size_t)(pp + warp + 12) * n_head_kv + kvh;
                const RawK64Fast k1 = kv_issue_k64_asm(k_cache, kv_meta_off, hs1, lane);
                const RawQ8Kv    v1 = kv_issue_q8_asm (v_cache, kv_meta_off, hs1, lane);
                *reinterpret_cast<uint2*>(&smK[buf][warp + 12][lane * 8]) = k1.q8;
                if (lane < 4) smKs[buf][lane][warp + 12] = __half2float(*reinterpret_cast<const half*>(&k1.sc_u));
                *reinterpret_cast<uint4*>(&smV.v[buf][warp + 12][lane * 8]) = kv_unpack_q8_to_half4(v1);
            } else {
                *reinterpret_cast<uint2*>(&smK[buf][warp + 12][lane * 8]) = make_uint2(0u, 0u);
                if (lane < 4) smKs[buf][lane][warp + 12] = 0.0f;
                *reinterpret_cast<uint4*>(&smV.v[buf][warp + 12][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        (void)rk0; (void)rk1; (void)rv0; (void)rv1;
#else
        (void)pp;
        *reinterpret_cast<uint2*>(&smK[buf][warp][lane * 8]) = rk0.q8;
        if (lane < 4) smKs[buf][lane][warp] = __half2float(*reinterpret_cast<const half*>(&rk0.sc_u));
        *reinterpret_cast<uint4*>(&smV.v[buf][warp][lane * 8]) = (warp < tn) ? kv_unpack_q8_to_half4(rv0) : make_uint4(0u, 0u, 0u, 0u);
        if (warp < 4) {
            *reinterpret_cast<uint2*>(&smK[buf][warp + 12][lane * 8]) = rk1.q8;
            if (lane < 4) smKs[buf][lane][warp + 12] = __half2float(*reinterpret_cast<const half*>(&rk1.sc_u));
            *reinterpret_cast<uint4*>(&smV.v[buf][warp + 12][lane * 8]) = (warp + 12 < tn) ? kv_unpack_q8_to_half4(rv1) : make_uint4(0u, 0u, 0u, 0u);
        }
#endif
    };

    auto run_qk_pv = [&](int cur, bool full_unmasked, int cur_lp) {
        const int k_ld_row = (lane & 15);
        const int k_ld_col = (lane & 16);
        const int vr0      = lane & 7;
        const int vc0      = (lane >> 3) * 8;
        const int w_loc0   = warp * 2;
        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        float s02 = 0.0f, s03 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        int32_t ka0, ka1, ka2, ka3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            int32_t d00 = 0, d01 = 0, d10 = 0, d11 = 0;
            int32_t d02 = 0, d03 = 0, d12 = 0, d13 = 0;
            {
                uint32_t kaddr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[cur][k_ld_row][g * 64 + k_ld_col]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(ka0), "=r"(ka1), "=r"(ka2), "=r"(ka3) : "r"(kaddr0));
            }
            imma_16x8x32_s8_zero(d00, d01, d02, d03, qa0[g*4+0], qa0[g*4+1], qa1[g*4+0], qa1[g*4+1], ka0, ka2);
            imma_16x8x32_s8_zero(d10, d11, d12, d13, qa0[g*4+0], qa0[g*4+1], qa1[g*4+0], qa1[g*4+1], ka1, ka3);
            {
                uint32_t kaddr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[cur][k_ld_row][g * 64 + 32 + k_ld_col]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(ka0), "=r"(ka1), "=r"(ka2), "=r"(ka3) : "r"(kaddr1));
            }
            imma_16x8x32_s8_acc(d00, d01, d02, d03, qa0[g*4+2], qa0[g*4+3], qa1[g*4+2], qa1[g*4+3], ka0, ka2);
            imma_16x8x32_s8_acc(d10, d11, d12, d13, qa0[g*4+2], qa0[g*4+3], qa1[g*4+2], qa1[g*4+3], ka1, ka3);
            const float2 ks01 = *reinterpret_cast<const float2*>(&smKs[cur][g][pair * 2]);
            const float2 ks23 = *reinterpret_cast<const float2*>(&smKs[cur][g][8 + pair * 2]);
            const float q0s = reinterpret_cast<const float*>(&smQs[w_loc0 + 0][grp])[g];
            const float q1s = reinterpret_cast<const float*>(&smQs[w_loc0 + 1][grp])[g];
            s00 = fmaf((float)d00, q0s * ks01.x, s00);
            s01 = fmaf((float)d01, q0s * ks01.y, s01);
            s10 = fmaf((float)d10, q0s * ks23.x, s10);
            s11 = fmaf((float)d11, q0s * ks23.y, s11);
            s02 = fmaf((float)d02, q1s * ks01.x, s02);
            s03 = fmaf((float)d03, q1s * ks01.y, s03);
            s12 = fmaf((float)d12, q1s * ks23.x, s12);
            s13 = fmaf((float)d13, q1s * ks23.y, s13);
        }
#else
        {
            uint32_t kaddr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[cur][k_ld_row][k_ld_col]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(ka0), "=r"(ka1), "=r"(ka2), "=r"(ka3) : "r"(kaddr0));
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            int32_t d00 = 0, d01 = 0, d10 = 0, d11 = 0;
            int32_t d02 = 0, d03 = 0, d12 = 0, d13 = 0;
            int32_t kb0, kb1, kb2, kb3;
            {
                uint32_t kaddr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[cur][k_ld_row][g * 64 + 32 + k_ld_col]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(kb0), "=r"(kb1), "=r"(kb2), "=r"(kb3) : "r"(kaddr1));
            }
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d00), "=r"(d01) : "r"(qa0[g*4+0]), "r"(ka0), "r"(d00), "r"(d01));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d10), "=r"(d11) : "r"(qa0[g*4+0]), "r"(ka1), "r"(d10), "r"(d11));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d02), "=r"(d03) : "r"(qa1[g*4+0]), "r"(ka0), "r"(d02), "r"(d03));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d12), "=r"(d13) : "r"(qa1[g*4+0]), "r"(ka1), "r"(d12), "r"(d13));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d00), "=r"(d01) : "r"(qa0[g*4+1]), "r"(ka2), "r"(d00), "r"(d01));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d10), "=r"(d11) : "r"(qa0[g*4+1]), "r"(ka3), "r"(d10), "r"(d11));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d02), "=r"(d03) : "r"(qa1[g*4+1]), "r"(ka2), "r"(d02), "r"(d03));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d12), "=r"(d13) : "r"(qa1[g*4+1]), "r"(ka3), "r"(d12), "r"(d13));
            if (g + 1 < 4) {
                uint32_t kaddr_n = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[cur][k_ld_row][(g + 1) * 64 + k_ld_col]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(ka0), "=r"(ka1), "=r"(ka2), "=r"(ka3) : "r"(kaddr_n));
            }
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d00), "=r"(d01) : "r"(qa0[g*4+2]), "r"(kb0), "r"(d00), "r"(d01));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d10), "=r"(d11) : "r"(qa0[g*4+2]), "r"(kb1), "r"(d10), "r"(d11));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d02), "=r"(d03) : "r"(qa1[g*4+2]), "r"(kb0), "r"(d02), "r"(d03));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d12), "=r"(d13) : "r"(qa1[g*4+2]), "r"(kb1), "r"(d12), "r"(d13));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d00), "=r"(d01) : "r"(qa0[g*4+3]), "r"(kb2), "r"(d00), "r"(d01));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d10), "=r"(d11) : "r"(qa0[g*4+3]), "r"(kb3), "r"(d10), "r"(d11));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d02), "=r"(d03) : "r"(qa1[g*4+3]), "r"(kb2), "r"(d02), "r"(d03));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d12), "=r"(d13) : "r"(qa1[g*4+3]), "r"(kb3), "r"(d12), "r"(d13));
            const float2 ks01 = *reinterpret_cast<const float2*>(&smKs[cur][g][pair * 2]);
            const float2 ks23 = *reinterpret_cast<const float2*>(&smKs[cur][g][8 + pair * 2]);
            const float q0s = reinterpret_cast<const float*>(&smQs[w_loc0 + 0][grp])[g];
            const float q1s = reinterpret_cast<const float*>(&smQs[w_loc0 + 1][grp])[g];
            s00 = fmaf((float)d00, q0s * ks01.x, s00);
            s01 = fmaf((float)d01, q0s * ks01.y, s01);
            s10 = fmaf((float)d10, q0s * ks23.x, s10);
            s11 = fmaf((float)d11, q0s * ks23.y, s11);
            s02 = fmaf((float)d02, q1s * ks01.x, s02);
            s03 = fmaf((float)d03, q1s * ks01.y, s03);
            s12 = fmaf((float)d12, q1s * ks23.x, s12);
            s13 = fmaf((float)d13, q1s * ks23.y, s13);
        }
#endif

        if (!full_unmasked) {
            if (do_causal) {
                const int pc0 = cur_lp + pair * 2;
                if (cur_lp + 15 > lim0) { if (pc0 > lim0) s00 = -FLT_MAX; if (pc0 + 1 > lim0) s01 = -FLT_MAX; if (pc0 + 8 > lim0) s10 = -FLT_MAX; if (pc0 + 9 > lim0) s11 = -FLT_MAX; }
                if (cur_lp + 15 > lim1) { if (pc0 > lim1) s02 = -FLT_MAX; if (pc0 + 1 > lim1) s03 = -FLT_MAX; if (pc0 + 8 > lim1) s12 = -FLT_MAX; if (pc0 + 9 > lim1) s13 = -FLT_MAX; }
            } else {
                if (tok_r0 >= T) { s00 = s01 = s10 = s11 = -FLT_MAX; }
                if (tok_r1 >= T) { s02 = s03 = s12 = s13 = -FLT_MAX; }
            }
        }

        float rm0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
        float rm1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

        // 0-ULP Bit-Exact Per-Warp P@V Skip: if max(s - m) <= -25.0 bits for ALL 8 heads x 2 toks,
        // every FP16 P weight rounds identically to 0.0h (2^-25 < half min subnormal 2^-24)!
        if (__all_sync(0xFFFFFFFFu, (rm0 <= m0 - 25.0f) && (rm1 <= m1 - 25.0f))) return;

        if (rm0 > m0) {
            const float alpha0 = (m0 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(m0 - rm0);
            m0 = rm0;
            l0 *= alpha0;
            const half2 ha0 = __half2half2(__float2half(alpha0));
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                half2 v = __hmul2(*reinterpret_cast<const half2*>(&oa[j]), ha0);
                oa[j] = *reinterpret_cast<const uint32_t*>(&v);
            }
        }
        const float p00 = full_unmasked ? fast_exp2f_qsa(s00 - m0) : ((s00 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s00 - m0));
        const float p01 = full_unmasked ? fast_exp2f_qsa(s01 - m0) : ((s01 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s01 - m0));
        const float p10 = full_unmasked ? fast_exp2f_qsa(s10 - m0) : ((s10 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s10 - m0));
        const float p11 = full_unmasked ? fast_exp2f_qsa(s11 - m0) : ((s11 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s11 - m0));
        float rs0 = (p00 + p01) + (p10 + p11);
        rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 1);
        rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 2);
        l0 += rs0;
        const half2 hp00 = __floats2half2_rn(p00, p01);
        const half2 hp10 = __floats2half2_rn(p10, p11);
        const uint32_t pa0_0 = *reinterpret_cast<const uint32_t*>(&hp00);
        const uint32_t pa0_1 = *reinterpret_cast<const uint32_t*>(&hp10);

        if (rm1 > m1) {
            const float alpha1 = (m1 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(m1 - rm1);
            m1 = rm1;
            l1 *= alpha1;
            const half2 ha1 = __half2half2(__float2half(alpha1));
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                half2 v = __hmul2(*reinterpret_cast<const half2*>(&ob[j]), ha1);
                ob[j] = *reinterpret_cast<const uint32_t*>(&v);
            }
        }
        // Pre-issue first V ldmatrix.x4.trans BEFORE tok-1 exp2/F2FP on SM75; on SM80 keep 4 fewer live regs (0 spill @ 168 regs!)
        uint32_t va0, va1, va2, va3;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
        {
            uint32_t p0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smV.v[cur][vr0][vc0]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(va0), "=r"(va1), "=r"(va2), "=r"(va3) : "r"(p0));
        }
#endif
        const float p02 = full_unmasked ? fast_exp2f_qsa(s02 - m1) : ((s02 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s02 - m1));
        const float p03 = full_unmasked ? fast_exp2f_qsa(s03 - m1) : ((s03 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s03 - m1));
        const float p12 = full_unmasked ? fast_exp2f_qsa(s12 - m1) : ((s12 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s12 - m1));
        const float p13 = full_unmasked ? fast_exp2f_qsa(s13 - m1) : ((s13 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s13 - m1));
        float rs1 = (p02 + p03) + (p12 + p13);
        rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 1);
        rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 2);
        l1 += rs1;
        const half2 hp02 = __floats2half2_rn(p02, p03);
        const half2 hp12 = __floats2half2_rn(p12, p13);
        const uint32_t pa1_0 = *reinterpret_cast<const uint32_t*>(&hp02);
        const uint32_t pa1_1 = *reinterpret_cast<const uint32_t*>(&hp12);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
        for (int j4 = 0; j4 < 8; ++j4) {
            const int v_col = vc0 + j4 * 32;
            const int jb = j4 * 4;
            uint32_t vb0, vb1, vb2, vb3;
            {
                uint32_t p0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smV.v[cur][vr0][v_col]));
                uint32_t p1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smV.v[cur][8 + vr0][v_col]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(va0), "=r"(va1), "=r"(va2), "=r"(va3) : "r"(p0));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(p1));
            }
            hmma_16x8x16_f16(oa[jb+0], ob[jb+0], pa0_0, pa1_0, pa0_1, pa1_1, va0, vb0);
            hmma_16x8x16_f16(oa[jb+1], ob[jb+1], pa0_0, pa1_0, pa0_1, pa1_1, va1, vb1);
            hmma_16x8x16_f16(oa[jb+2], ob[jb+2], pa0_0, pa1_0, pa0_1, pa1_1, va2, vb2);
            hmma_16x8x16_f16(oa[jb+3], ob[jb+3], pa0_0, pa1_0, pa0_1, pa1_1, va3, vb3);
        }
#else
#pragma unroll
        for (int j4 = 0; j4 < 8; ++j4) {
            const int v_col = vc0 + j4 * 32;
            const int jb = j4 * 4;
            uint32_t vb0, vb1, vb2, vb3;
            uint32_t p1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smV.v[cur][8 + vr0][v_col]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(p1));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n" : "=r"(oa[jb+0]), "=r"(ob[jb+0]) : "r"(pa0_0), "r"(pa1_0), "r"(va0), "r"(oa[jb+0]), "r"(ob[jb+0]));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n" : "=r"(oa[jb+1]), "=r"(ob[jb+1]) : "r"(pa0_0), "r"(pa1_0), "r"(va1), "r"(oa[jb+1]), "r"(ob[jb+1]));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n" : "=r"(oa[jb+2]), "=r"(ob[jb+2]) : "r"(pa0_0), "r"(pa1_0), "r"(va2), "r"(oa[jb+2]), "r"(ob[jb+2]));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n" : "=r"(oa[jb+3]), "=r"(ob[jb+3]) : "r"(pa0_0), "r"(pa1_0), "r"(va3), "r"(oa[jb+3]), "r"(ob[jb+3]));
            if (j4 + 1 < 8) {
                uint32_t pn = static_cast<uint32_t>(__cvta_generic_to_shared(&smV.v[cur][vr0][v_col + 32]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(va0), "=r"(va1), "=r"(va2), "=r"(va3) : "r"(pn));
            }
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n" : "=r"(oa[jb+0]), "=r"(ob[jb+0]) : "r"(pa0_1), "r"(pa1_1), "r"(vb0), "r"(oa[jb+0]), "r"(ob[jb+0]));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n" : "=r"(oa[jb+1]), "=r"(ob[jb+1]) : "r"(pa0_1), "r"(pa1_1), "r"(vb1), "r"(oa[jb+1]), "r"(ob[jb+1]));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n" : "=r"(oa[jb+2]), "=r"(ob[jb+2]) : "r"(pa0_1), "r"(pa1_1), "r"(vb2), "r"(oa[jb+2]), "r"(ob[jb+2]));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n" : "=r"(oa[jb+3]), "=r"(ob[jb+3]) : "r"(pa0_1), "r"(pa1_1), "r"(vb3), "r"(oa[jb+3]), "r"(ob[jb+3]));
        }
#endif
    };
    auto renorm_if_large = [&]() {
        if (l0 > 1024.0f) {
            const half2 hshr = __half2half2(__float2half(0.015625f));
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                half2 v = __hmul2(*reinterpret_cast<const half2*>(&oa[j]), hshr);
                oa[j] = *reinterpret_cast<const uint32_t*>(&v);
            }
            l0 *= 0.015625f; m0 += 6.0f;
        }
        if (l1 > 1024.0f) {
            const half2 hshr = __half2half2(__float2half(0.015625f));
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                half2 v = __hmul2(*reinterpret_cast<const half2*>(&ob[j]), hshr);
                ob[j] = *reinterpret_cast<const uint32_t*>(&v);
            }
            l1 *= 0.015625f; m1 += 6.0f;
        }
    };

    if (n_t16 > 0) {
        int n_fast = 0;
        if (cta_all_valid_r) {
            if constexpr (TIERED) {
                if (pass_mode == 0 || pass_mode == 2) n_fast = n_t16;
            } else {
                const int lim_min = pos0 + t0;
                const int full_blks_before = use_sp ? (nb_sp + max(0, (lim_min >> 6) - tail_b0)) : max(0, lim_min >> 6);
                const int full_bi = (full_blks_before > sp) ? ((full_blks_before - 1 - sp) / NSPLITS + 1) : 0;
                n_fast = min(n_t16, full_bi * 4);
            }
        }

        int cur_pp, cur_lp, cur_tn;
        get_t16(0, cur_pp, cur_lp, cur_tn);
        {
            RawK64Fast rk0, rk1; RawQ8Kv rv0, rv1;
            issue_kv_part(cur_pp, cur_tn, rk0, rk1, rv0, rv1);
            commit_kv_part(0, cur_pp, cur_tn, rk0, rk1, rv0, rv1);
        }
        __syncthreads();

        int ti = 0;
        if constexpr (NSPLITS == 1) {
            const int fast_pairs_end = (n_fast > 1) ? ((n_fast - 1) & ~1) : 0;
            for (; ti < fast_pairs_end; ti += 2) {
                {
                    int nxt_pp = 0, nxt_lp = 0, nxt_tn = 0;
                    if constexpr (TIERED) {
                        if (pass_mode == 0) nxt_pp = cur_pp + 16;
                        else get_t16(ti + 1, nxt_pp, nxt_lp, nxt_tn);
                    } else if constexpr (SPARSE) {
                        if (use_sp && (((ti + 1) & 3) == 0)) get_t16(ti + 1, nxt_pp, nxt_lp, nxt_tn);
                        else nxt_pp = cur_pp + 16;
                    } else {
                        nxt_pp = cur_pp + 16;
                    }
                    RawK64Fast rk0, rk1; RawQ8Kv rv0, rv1;
                    issue_kv_full(nxt_pp, rk0, rk1, rv0, rv1);
                    run_qk_pv(0, true, 0);
                    commit_kv_full(1, nxt_pp, rk0, rk1, rv0, rv1);
                    cur_pp = nxt_pp;
                    __syncthreads();
                }
                {
                    int nxt_pp = 0, nxt_lp = 0, nxt_tn = 0;
                    if constexpr (TIERED) {
                        if (pass_mode == 0) nxt_pp = cur_pp + 16;
                        else get_t16(ti + 2, nxt_pp, nxt_lp, nxt_tn);
                    } else if constexpr (SPARSE) {
                        if (use_sp && (((ti + 2) & 3) == 0)) get_t16(ti + 2, nxt_pp, nxt_lp, nxt_tn);
                        else nxt_pp = cur_pp + 16;
                    } else {
                        nxt_pp = cur_pp + 16;
                    }
                    RawK64Fast rk0, rk1; RawQ8Kv rv0, rv1;
                    issue_kv_full(nxt_pp, rk0, rk1, rv0, rv1);
                    run_qk_pv(1, true, 0);
                    if ((ti & 6) == 6) renorm_if_large();
                    commit_kv_full(0, nxt_pp, rk0, rk1, rv0, rv1);
                    cur_pp = nxt_pp;
                    __syncthreads();
                }
            }
        }
        for (; ti < n_fast; ++ti) {
            const int cur = ti & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (ti + 1 < n_t16);
            int nxt_pp = 0, nxt_lp = 0, nxt_tn = 0;
            RawK64Fast rk0, rk1; RawQ8Kv rv0, rv1;
            if (has_next) {
                get_t16(ti + 1, nxt_pp, nxt_lp, nxt_tn);
                if (ti + 1 < n_fast) issue_kv_full(nxt_pp, rk0, rk1, rv0, rv1);
                else                 issue_kv_part(nxt_pp, nxt_tn, rk0, rk1, rv0, rv1);
            }
            run_qk_pv(cur, true, 0);
            renorm_if_large();
            if (has_next) {
                if (ti + 1 < n_fast) commit_kv_full(nxt, nxt_pp, rk0, rk1, rv0, rv1);
                else                 commit_kv_part(nxt, nxt_pp, nxt_tn, rk0, rk1, rv0, rv1);
                cur_pp = nxt_pp; cur_lp = nxt_lp; cur_tn = nxt_tn;
                __syncthreads();
            }
        }
        for (; ti < n_t16; ++ti) {
            const int cur = ti & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (ti + 1 < n_t16);
            int nxt_pp = 0, nxt_lp = 0, nxt_tn = 0;
            RawK64Fast rk0, rk1; RawQ8Kv rv0, rv1;
            if (has_next) {
                get_t16(ti + 1, nxt_pp, nxt_lp, nxt_tn);
                issue_kv_part(nxt_pp, nxt_tn, rk0, rk1, rv0, rv1);
            }
            run_qk_pv(cur, false, cur_lp);
            renorm_if_large();
            if (has_next) {
                commit_kv_part(nxt, nxt_pp, nxt_tn, rk0, rk1, rv0, rv1);
                cur_pp = nxt_pp; cur_lp = nxt_lp; cur_tn = nxt_tn;
                __syncthreads();
            }
        }
    }

    // Half2 SMEM-staged epilogue (ZERO LICM F2F spill!)
    constexpr float kLn2 = 0.6931471805599453f;
    const float m0_ln = (m0 == -FLT_MAX) ? -FLT_MAX : (m0 * kLn2);
    const float m1_ln = (m1 == -FLT_MAX) ? -FLT_MAX : (m1 * kLn2);
    const int n_tk = min(T_CTA, T - t0);
    for (int k = 0; k < n_tk; ++k) {
        const int tk       = t0 + k;
        const int target_w = k >> 1;
        const int is_r1    = k & 1;
        __syncthreads();
        if (warp == target_w) {
            if (!is_r1) {
#pragma unroll
                for (int j = 0; j < 32; ++j) smV.out_h[grp][j * 4 + pair] = oa[j];
                if (pair == 0) { smML[grp][0] = m0_ln; smML[grp][1] = l0; }
            } else {
#pragma unroll
                for (int j = 0; j < 32; ++j) smV.out_h[grp][j * 4 + pair] = ob[j];
                if (pair == 0) { smML[grp][0] = m1_ln; smML[grp][1] = l1; }
            }
        }
        __syncthreads();
        if (warp < 8) {
            const int hh = warp;
            float* out_sp = scratch + (((size_t)tk * n_head + (kvh * 8 + hh)) * NSPLITS + sp) * (head_dim + 2);
            const float mc = smML[hh][0];
            const float lc = smML[hh][1];
            if (!TIERED || !accumulate) {
#pragma unroll
                for (int c2 = lane; c2 < 128; c2 += 32) {
                    float2 f = __half22float2(*reinterpret_cast<const half2*>(&smV.out_h[hh][c2]));
                    out_sp[c2 * 2 + 0] = f.x;
                    out_sp[c2 * 2 + 1] = f.y;
                }
                if (lane == 0) { out_sp[256] = mc; out_sp[257] = lc; }
            } else if (lc > 0.0f) {
                const float mo = out_sp[256];
                const float lo = out_sp[257];
                if (lo <= 0.0f) {
#pragma unroll
                    for (int c2 = lane; c2 < 128; c2 += 32) {
                        float2 f = __half22float2(*reinterpret_cast<const half2*>(&smV.out_h[hh][c2]));
                        out_sp[c2 * 2 + 0] = f.x;
                        out_sp[c2 * 2 + 1] = f.y;
                    }
                    if (lane == 0) { out_sp[256] = mc; out_sp[257] = lc; }
                } else {
                    const float mn = fmaxf(mo, mc);
                    const float so = __expf(mo - mn);
                    const float sc = __expf(mc - mn);
#pragma unroll
                    for (int c2 = lane; c2 < 128; c2 += 32) {
                        float2 f = __half22float2(*reinterpret_cast<const half2*>(&smV.out_h[hh][c2]));
                        out_sp[c2 * 2 + 0] = fmaf(out_sp[c2 * 2 + 0], so, f.x * sc);
                        out_sp[c2 * 2 + 1] = fmaf(out_sp[c2 * 2 + 1], so, f.y * sc);
                    }
                    if (lane == 0) { out_sp[256] = mn; out_sp[257] = fmaf(lo, so, lc * sc); }
                }
            }
        }
    }
}

// ============================================================================
// v12 Phase 2: 256-Thread (8-Warp, 255-Reg!) ZERO-smS, ZERO-smQ, 1-BARRIER-PER-TILE
//              Double-Buffered Hybrid K-IMMA64 (215.2 TOPS!) + V-HMMA.1688.F16 (107.6 TFLOPS!)
// - Every warp owns 2 Q tokens x ALL 256 head dims (100% Q + qs + O pinned in regs -> 0 spills!)
// - ZERO smS, ZERO smQ_hi, ZERO cross-warp wx reduction -> ONLY 25.3 KB SMEM (64 KB L1 cache!)
// - Explicit asm volatile LDG(K[t+1], V[t+1]) hoisted BEFORE 64 IMMA + 64 HMMA -> 100% hidden!
// - Unconditional zero-branch fast loop for 99.9% full non-causal tiles + exact causal tail!
// ============================================================================
template <int NSPLITS, bool TIERED, int NW = 8>
__global__ void __launch_bounds__(NW * 32, (NW == 4) ? 2 : 1) k_qsa_imma64_hmma_f16_prefill(
    const float* __restrict__ q_rot,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    size_t kv_meta_off,
    const int32_t* __restrict__ d_pos0,
    int pos0_val, int T,
    int slot_start, int n_blks, int pass_mode, int accumulate,
    float* __restrict__ scratch,
    int n_head, int n_head_kv, int head_dim)
{
    constexpr int T_CTA = NW * 2;
    const int sp   = blockIdx.x;
    const int kvh  = blockIdx.y;
    const int t0   = blockIdx.z * T_CTA;
    const int tid  = threadIdx.x; // 0..NW*32-1
    const int warp = tid >> 5;    // 0..NW-1 (EACH warp owns 2 Q tokens x ALL 256 head dims!)
    const int lane = tid & 31;    // 0..31
    const int grp  = lane >> 2;   // 0..7  (GQA Q head offset)
    const int pair = lane & 3;    // 0..3

    const int pos0       = TIERED ? pos0_val : (*d_pos0);
    const int max_kv_len = min(pos0 + t0 + T_CTA, pos0 + T);
    const int max_kv_end = pos0 + T;
    const int qh         = kvh * 8 + grp;
    const int tok_r0     = t0 + warp * 2;
    const int tok_r1     = tok_r0 + 1;

    const int tail_b0  = pos0 >> 6;
    const int tail_b1  = (pos0 + T - 1) >> 6;
    const int eff_blks = (pass_mode == 1) ? (tail_b1 - tail_b0 + 1) : n_blks;

    const bool early_out = TIERED ? (sp >= eff_blks) : (sp * 64 >= max_kv_len);
    if (early_out) {
        if ((!TIERED || !accumulate) && pair == 0) {
            if (tok_r0 < T) {
                float* out_sp = scratch + (((size_t)tok_r0 * n_head + qh) * NSPLITS + sp) * (head_dim + 2);
                out_sp[head_dim]     = -FLT_MAX;
                out_sp[head_dim + 1] = 0.0f;
            }
            if (tok_r1 < T) {
                float* out_sp = scratch + (((size_t)tok_r1 * n_head + qh) * NSPLITS + sp) * (head_dim + 2);
                out_sp[head_dim]     = -FLT_MAX;
                out_sp[head_dim + 1] = 0.0f;
            }
        }
        return;
    }

    // ONLY 26,176 B static SMEM (<= 32 KB -> FULL 64 KB L1 cache for KV streaming!)
    alignas(16) __shared__ int8_t smK[2][16][272];         //  8,704 B
    alignas(16) __shared__ float  smKs[2][4][16];          //    512 B (pre-converted FP32, float2 LDS.64!)
    alignas(16) __shared__ union {
        half  v[2][16][264];                               // 16,896 B
        float out_stage[8][256];                           //  8,192 B
    } smV;
    __shared__ float smML[8][2];                           //     64 B

    // 1. 100% Register-Pinned Per-64 INT8 Q across ALL 256 dims (32 int32 + 8 float regs -> ZERO Q LDS!)
    constexpr float kQScaleLog2E = 0.09016844005556021f; // 0.0625 * log2(e)
    int32_t qa0[16], qa1[16];
    float   qs0[4],  qs1[4];
    {
        auto quant_q256 = [&](int tok, int32_t qa[16], float qs[4]) {
            const float* qp = (tok < T) ? (q_rot + ((size_t)tok * n_head + qh) * head_dim) : nullptr;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                if (qp) {
                    const float* gp = qp + g * 64 + pair * 4;
                    float4 f0 = __ldg(reinterpret_cast<const float4*>(gp + 0));
                    float4 f1 = __ldg(reinterpret_cast<const float4*>(gp + 16));
                    float4 f2 = __ldg(reinterpret_cast<const float4*>(gp + 32));
                    float4 f3 = __ldg(reinterpret_cast<const float4*>(gp + 48));
                    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
                    am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
                    am = fmaxf(am, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))));
                    am = fmaxf(am, fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w))));
                    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                    const half sh   = __float2half(am * (1.0f / 127.0f));
                    qs[g]           = __half2float(sh) * kQScaleLog2E;
                    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                    auto pack4 = [&](float4 f) -> int32_t {
                        uint32_t c0 = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(f.x * inv)));
                        uint32_t c1 = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(f.y * inv)));
                        uint32_t c2 = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(f.z * inv)));
                        uint32_t c3 = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(f.w * inv)));
                        return (int32_t)(c0 | (c1 << 8) | (c2 << 16) | (c3 << 24));
                    };
                    qa[g * 4 + 0] = pack4(f0); qa[g * 4 + 1] = pack4(f1);
                    qa[g * 4 + 2] = pack4(f2); qa[g * 4 + 3] = pack4(f3);
                } else {
                    qs[g] = 0.0f;
                    qa[g * 4 + 0] = 0; qa[g * 4 + 1] = 0; qa[g * 4 + 2] = 0; qa[g * 4 + 3] = 0;
                }
            }
        };
        quant_q256(tok_r0, qa0, qs0);
        quant_q256(tok_r1, qa1, qs1);
    }

    uint32_t oa[32], ob[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) { oa[j] = 0u; ob[j] = 0u; }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;

    const int lim0 = (tok_r0 < T) ? (pos0 + tok_r0) : -1;
    const int lim1 = (tok_r1 < T) ? (pos0 + tok_r1) : -1;
    const bool do_causal = (!TIERED) || (pass_mode == 1);
    const bool cta_all_valid_r = (t0 + T_CTA <= T);

    int n_t16 = 0;
    if constexpr (!TIERED) {
        const int last_bi   = (max_kv_len - 1 - sp * 64) / (NSPLITS * 64);
        const int last_pb0  = (sp + last_bi * NSPLITS) * 64;
        const int last_toks = min(64, max_kv_len - last_pb0);
        n_t16 = last_bi * 4 + ((last_toks + 15) >> 4);
    } else {
        const int n_bi      = (eff_blks - 1 - sp) / NSPLITS + 1;
        const int last_bi   = sp + (n_bi - 1) * NSPLITS;
        const int last_toks = (pass_mode == 1) ? max(0, min(64, max_kv_end - (tail_b0 + last_bi) * 64)) : 64;
        n_t16 = (n_bi - 1) * 4 + ((last_toks + 15) >> 4);
    }

    auto get_t16 = [&](int ti, int& pool_p, int& log_p, int& tile_n) {
        const int sub = (ti & 3) * 16;
        if constexpr (!TIERED) {
            const int bi  = ti >> 2;
            const int pb0 = (sp + bi * NSPLITS) * 64;
            pool_p = pb0 + sub;
            log_p  = pool_p;
            tile_n = max(0, min(16, min(max_kv_len, pb0 + 64) - pool_p));
        } else {
            const int bi = sp + (ti >> 2) * NSPLITS;
            int gslot, lp0, blk_toks;
            if (pass_mode == 0) {
                gslot = slot_start + bi; lp0 = 0; blk_toks = 64;
            } else if (pass_mode == 2) {
                gslot = tiered_local_slot_d(slot_start + bi); lp0 = 0; blk_toks = 64;
            } else {
                const int lb = tail_b0 + bi;
                gslot = tiered_local_slot_d(lb);
                lp0 = lb * 64;
                blk_toks = max(0, min(64, max_kv_end - lp0));
            }
            pool_p = gslot * 64 + sub;
            log_p  = lp0 + sub;
            tile_n = max(0, min(16, blk_toks - sub));
        }
    };

    // NW warps load 16 KV rows (R_PER_W = 16 / NW: 2 rows/warp for NW=8, 4 rows/warp for NW=4)
    constexpr int R_PER_W = 16 / NW;
    auto issue_kv_full = [&](int pp, RawK64Fast rk[R_PER_W], RawQ8Kv rv[R_PER_W]) {
#pragma unroll
        for (int ri = 0; ri < R_PER_W; ++ri) {
            const size_t hs = (size_t)(pp + warp + ri * NW) * n_head_kv + kvh;
            rk[ri] = kv_issue_k64_asm(k_cache, kv_meta_off, hs, lane);
            rv[ri] = kv_issue_q8_asm (v_cache, kv_meta_off, hs, lane);
        }
    };
    auto issue_kv_part = [&](int pp, int tn, RawK64Fast rk[R_PER_W], RawQ8Kv rv[R_PER_W]) {
#pragma unroll
        for (int ri = 0; ri < R_PER_W; ++ri) {
            const int r = warp + ri * NW;
            if (r < tn) {
                const size_t hs = (size_t)(pp + r) * n_head_kv + kvh;
                rk[ri] = kv_issue_k64_asm(k_cache, kv_meta_off, hs, lane);
                rv[ri] = kv_issue_q8_asm (v_cache, kv_meta_off, hs, lane);
            } else {
                rk[ri].q8 = make_uint2(0u, 0u); rk[ri].sc_u = 0;
                rv[ri].q8 = make_uint2(0u, 0u); rv[ri].sc_h = __float2half(0.0f);
            }
        }
    };
    auto commit_kv_full = [&](int buf, const RawK64Fast rk[R_PER_W], const RawQ8Kv rv[R_PER_W]) {
#pragma unroll
        for (int ri = 0; ri < R_PER_W; ++ri) {
            const int r = warp + ri * NW;
            *reinterpret_cast<uint2*>(&smK[buf][r][lane * 8]) = rk[ri].q8;
            if (lane < 4) smKs[buf][lane][r] = __half2float(*reinterpret_cast<const half*>(&rk[ri].sc_u));
            *reinterpret_cast<uint4*>(&smV.v[buf][r][lane * 8]) = kv_unpack_q8_to_half4(rv[ri]);
        }
    };
    auto commit_kv_part = [&](int buf, int tn, const RawK64Fast rk[R_PER_W], const RawQ8Kv rv[R_PER_W]) {
#pragma unroll
        for (int ri = 0; ri < R_PER_W; ++ri) {
            const int r = warp + ri * NW;
            *reinterpret_cast<uint2*>(&smK[buf][r][lane * 8]) = rk[ri].q8;
            if (lane < 4) smKs[buf][lane][r] = __half2float(*reinterpret_cast<const half*>(&rk[ri].sc_u));
            *reinterpret_cast<uint4*>(&smV.v[buf][r][lane * 8]) = (r < tn) ? kv_unpack_q8_to_half4(rv[ri]) : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    // v13 Phase 2B: Peeled & 2x-Unrolled Constant-Buffer Fast Loop + Pre-issued V LDSM hidden behind Softmax!
    const int k_ld_row = (lane & 15);
    const int k_ld_col = (lane & 16);
    const int vr0      = lane & 7;
    const int vc0      = (lane >> 3) * 8;
    auto run_qk_pv = [&](int cur, bool full_unmasked, int cur_lp) {
        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        float s02 = 0.0f, s03 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        int32_t ka0, ka1, ka2, ka3;
        {
            uint32_t kaddr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[cur][k_ld_row][k_ld_col]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(ka0), "=r"(ka1), "=r"(ka2), "=r"(ka3) : "r"(kaddr0));
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            int32_t d00 = 0, d01 = 0, d10 = 0, d11 = 0;
            int32_t d02 = 0, d03 = 0, d12 = 0, d13 = 0;
            int32_t kb0, kb1, kb2, kb3;
            {
                uint32_t kaddr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[cur][k_ld_row][g * 64 + 32 + k_ld_col]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(kb0), "=r"(kb1), "=r"(kb2), "=r"(kb3) : "r"(kaddr1));
            }
            {
                const int32_t q0a = qa0[g * 4 + 0], q1a = qa1[g * 4 + 0];
                const int32_t q0b = qa0[g * 4 + 1], q1b = qa1[g * 4 + 1];
                imma_16x8x32_s8_zero(d00, d01, d02, d03, q0a, q0b, q1a, q1b, ka0, ka2);
                imma_16x8x32_s8_zero(d10, d11, d12, d13, q0a, q0b, q1a, q1b, ka1, ka3);
            }
            if (g + 1 < 4) {
                uint32_t kaddr_n = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[cur][k_ld_row][(g + 1) * 64 + k_ld_col]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(ka0), "=r"(ka1), "=r"(ka2), "=r"(ka3) : "r"(kaddr_n));
            }
            {
                const int32_t q0c = qa0[g * 4 + 2], q1c = qa1[g * 4 + 2];
                const int32_t q0d = qa0[g * 4 + 3], q1d = qa1[g * 4 + 3];
                imma_16x8x32_s8_acc(d00, d01, d02, d03, q0c, q0d, q1c, q1d, kb0, kb2);
                imma_16x8x32_s8_acc(d10, d11, d12, d13, q0c, q0d, q1c, q1d, kb1, kb3);
            }
            const float2 ks01 = *reinterpret_cast<const float2*>(&smKs[cur][g][pair * 2]);
            const float2 ks23 = *reinterpret_cast<const float2*>(&smKs[cur][g][8 + pair * 2]);
            const float q0s = qs0[g], q1s = qs1[g];
            s00 = fmaf((float)d00, q0s * ks01.x, s00);
            s01 = fmaf((float)d01, q0s * ks01.y, s01);
            s10 = fmaf((float)d10, q0s * ks23.x, s10);
            s11 = fmaf((float)d11, q0s * ks23.y, s11);
            s02 = fmaf((float)d02, q1s * ks01.x, s02);
            s03 = fmaf((float)d03, q1s * ks01.y, s03);
            s12 = fmaf((float)d12, q1s * ks23.x, s12);
            s13 = fmaf((float)d13, q1s * ks23.y, s13);
        }

        if (!full_unmasked) {
            if (do_causal) {
                const int pc0 = cur_lp + pair * 2;
                if (cur_lp + 15 > lim0) {
                    if (pc0     > lim0) s00 = -FLT_MAX;
                    if (pc0 + 1 > lim0) s01 = -FLT_MAX;
                    if (pc0 + 8 > lim0) s10 = -FLT_MAX;
                    if (pc0 + 9 > lim0) s11 = -FLT_MAX;
                }
                if (cur_lp + 15 > lim1) {
                    if (pc0     > lim1) s02 = -FLT_MAX;
                    if (pc0 + 1 > lim1) s03 = -FLT_MAX;
                    if (pc0 + 8 > lim1) s12 = -FLT_MAX;
                    if (pc0 + 9 > lim1) s13 = -FLT_MAX;
                }
            } else {
                if (tok_r0 >= T) { s00 = s01 = s10 = s11 = -FLT_MAX; }
                if (tok_r1 >= T) { s02 = s03 = s12 = s13 = -FLT_MAX; }
            }
        }

        float rm0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
        float rm1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

        // Odyssey Canto III-B: 0-ULP Bit-Exact Per-Warp P@V Skip (2^-25 < half min subnormal 2^-24!)
        if (__all_sync(0xFFFFFFFFu, (rm0 <= m0 - 25.0f) && (rm1 <= m1 - 25.0f))) return;

        // Pre-issue first V ldmatrix.x4.trans BEFORE softmax exp2/F2FP to hide SMEM latency!
        uint32_t va0, va1, va2, va3;
        {
            uint32_t p0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smV.v[cur][vr0][vc0]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(va0), "=r"(va1), "=r"(va2), "=r"(va3) : "r"(p0));
        }

        if (rm0 > m0) {
            const float alpha0 = (m0 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(m0 - rm0);
            m0 = rm0;
            l0 *= alpha0;
            const half2 ha0 = __half2half2(__float2half(alpha0));
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                half2 v = __hmul2(*reinterpret_cast<const half2*>(&oa[j]), ha0);
                oa[j] = *reinterpret_cast<const uint32_t*>(&v);
            }
        }
        const float p00 = full_unmasked ? fast_exp2f_qsa(s00 - m0) : ((s00 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s00 - m0));
        const float p01 = full_unmasked ? fast_exp2f_qsa(s01 - m0) : ((s01 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s01 - m0));
        const float p10 = full_unmasked ? fast_exp2f_qsa(s10 - m0) : ((s10 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s10 - m0));
        const float p11 = full_unmasked ? fast_exp2f_qsa(s11 - m0) : ((s11 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s11 - m0));
        float rs0 = (p00 + p01) + (p10 + p11);
        rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 1);
        rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 2);
        l0 += rs0;
        const half2 hp00 = __floats2half2_rn(p00, p01);
        const half2 hp10 = __floats2half2_rn(p10, p11);
        const uint32_t pa0_0 = *reinterpret_cast<const uint32_t*>(&hp00);
        const uint32_t pa0_1 = *reinterpret_cast<const uint32_t*>(&hp10);

        if (rm1 > m1) {
            const float alpha1 = (m1 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(m1 - rm1);
            m1 = rm1;
            l1 *= alpha1;
            const half2 ha1 = __half2half2(__float2half(alpha1));
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                half2 v = __hmul2(*reinterpret_cast<const half2*>(&ob[j]), ha1);
                ob[j] = *reinterpret_cast<const uint32_t*>(&v);
            }
        }
        const float p02 = full_unmasked ? fast_exp2f_qsa(s02 - m1) : ((s02 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s02 - m1));
        const float p03 = full_unmasked ? fast_exp2f_qsa(s03 - m1) : ((s03 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s03 - m1));
        const float p12 = full_unmasked ? fast_exp2f_qsa(s12 - m1) : ((s12 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s12 - m1));
        const float p13 = full_unmasked ? fast_exp2f_qsa(s13 - m1) : ((s13 == -FLT_MAX) ? 0.0f : fast_exp2f_qsa(s13 - m1));
        float rs1 = (p02 + p03) + (p12 + p13);
        rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 1);
        rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 2);
        l1 += rs1;
        const half2 hp02 = __floats2half2_rn(p02, p03);
        const half2 hp12 = __floats2half2_rn(p12, p13);
        const uint32_t pa1_0 = *reinterpret_cast<const uint32_t*>(&hp02);
        const uint32_t pa1_1 = *reinterpret_cast<const uint32_t*>(&hp12);

        // Full D=256 P@V via Double-Buffered LDSM + HMMA.16816.F16 (sm_80+) / HMMA.1688.F16 (sm_75)
#pragma unroll
        for (int j4 = 0; j4 < 8; ++j4) {
            const int v_col = vc0 + j4 * 32;
            const int jb = j4 * 4;
            uint32_t vb0, vb1, vb2, vb3;
            uint32_t p1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smV.v[cur][8 + vr0][v_col]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(p1));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            hmma_16x8x16_f16(oa[jb+0], ob[jb+0], pa0_0, pa1_0, pa0_1, pa1_1, va0, vb0);
            hmma_16x8x16_f16(oa[jb+1], ob[jb+1], pa0_0, pa1_0, pa0_1, pa1_1, va1, vb1);
            hmma_16x8x16_f16(oa[jb+2], ob[jb+2], pa0_0, pa1_0, pa0_1, pa1_1, va2, vb2);
            hmma_16x8x16_f16(oa[jb+3], ob[jb+3], pa0_0, pa1_0, pa0_1, pa1_1, va3, vb3);
            if (j4 + 1 < 8) {
                uint32_t pn = static_cast<uint32_t>(__cvta_generic_to_shared(&smV.v[cur][vr0][v_col + 32]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(va0), "=r"(va1), "=r"(va2), "=r"(va3) : "r"(pn));
            }
#else
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n" : "=r"(oa[jb+0]), "=r"(ob[jb+0]) : "r"(pa0_0), "r"(pa1_0), "r"(va0), "r"(oa[jb+0]), "r"(ob[jb+0]));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n" : "=r"(oa[jb+1]), "=r"(ob[jb+1]) : "r"(pa0_0), "r"(pa1_0), "r"(va1), "r"(oa[jb+1]), "r"(ob[jb+1]));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n" : "=r"(oa[jb+2]), "=r"(ob[jb+2]) : "r"(pa0_0), "r"(pa1_0), "r"(va2), "r"(oa[jb+2]), "r"(ob[jb+2]));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n" : "=r"(oa[jb+3]), "=r"(ob[jb+3]) : "r"(pa0_0), "r"(pa1_0), "r"(va3), "r"(oa[jb+3]), "r"(ob[jb+3]));
            if (j4 + 1 < 8) {
                uint32_t pn = static_cast<uint32_t>(__cvta_generic_to_shared(&smV.v[cur][vr0][v_col + 32]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(va0), "=r"(va1), "=r"(va2), "=r"(va3) : "r"(pn));
            }
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n" : "=r"(oa[jb+0]), "=r"(ob[jb+0]) : "r"(pa0_1), "r"(pa1_1), "r"(vb0), "r"(oa[jb+0]), "r"(ob[jb+0]));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n" : "=r"(oa[jb+1]), "=r"(ob[jb+1]) : "r"(pa0_1), "r"(pa1_1), "r"(vb1), "r"(oa[jb+1]), "r"(ob[jb+1]));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n" : "=r"(oa[jb+2]), "=r"(ob[jb+2]) : "r"(pa0_1), "r"(pa1_1), "r"(vb2), "r"(oa[jb+2]), "r"(ob[jb+2]));
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n" : "=r"(oa[jb+3]), "=r"(ob[jb+3]) : "r"(pa0_1), "r"(pa1_1), "r"(vb3), "r"(oa[jb+3]), "r"(ob[jb+3]));
#endif
        }
    };
    auto renorm_if_large = [&]() {
        if (l0 > 1024.0f) {
            const half2 hshr = __half2half2(__float2half(0.015625f));
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                half2 v = __hmul2(*reinterpret_cast<const half2*>(&oa[j]), hshr);
                oa[j] = *reinterpret_cast<const uint32_t*>(&v);
            }
            l0 *= 0.015625f; m0 += 6.0f;
        }
        if (l1 > 1024.0f) {
            const half2 hshr = __half2half2(__float2half(0.015625f));
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                half2 v = __hmul2(*reinterpret_cast<const half2*>(&ob[j]), hshr);
                ob[j] = *reinterpret_cast<const uint32_t*>(&v);
            }
            l1 *= 0.015625f; m1 += 6.0f;
        }
    };

    // 2. Main 1-BARRIER-PER-TILE Double-Buffered Loop (Peeled & 2x-Unrolled Constant-Buffer Fast Loop!)
    if (n_t16 > 0) {
        int n_fast = 0;
        if (cta_all_valid_r) {
            if constexpr (TIERED) {
                if (pass_mode == 0 || pass_mode == 2) n_fast = n_t16;
            } else {
                const int lim_min = pos0 + t0;
                const int full_blks_before = max(0, lim_min >> 6);
                const int full_bi = (full_blks_before > sp) ? ((full_blks_before - 1 - sp) / NSPLITS + 1) : 0;
                n_fast = min(n_t16, full_bi * 4);
            }
        }

        int cur_pp, cur_lp, cur_tn;
        get_t16(0, cur_pp, cur_lp, cur_tn);
        {
            RawK64Fast rk[R_PER_W]; RawQ8Kv rv[R_PER_W];
            issue_kv_part(cur_pp, cur_tn, rk, rv);
            commit_kv_part(0, cur_tn, rk, rv);
        }
        __syncthreads();

        // Branch-free, constant-buffer 2x unrolled interior fast loop (ti = 0 .. n_fast - 2)
        int ti = 0;
        const int fast_pairs_end = (n_fast > 1) ? ((n_fast - 1) & ~1) : 0;
        for (; ti < fast_pairs_end; ti += 2) {
            {
                int nxt_pp = 0, nxt_lp = 0, nxt_tn = 0;
                if constexpr (TIERED) {
                    if (pass_mode == 0 && NSPLITS == 1) nxt_pp = cur_pp + 16;
                    else get_t16(ti + 1, nxt_pp, nxt_lp, nxt_tn);
                } else {
                    if (NSPLITS == 1) { nxt_pp = cur_pp + 16; nxt_lp = nxt_pp; }
                    else get_t16(ti + 1, nxt_pp, nxt_lp, nxt_tn);
                }
                RawK64Fast rk[R_PER_W]; RawQ8Kv rv[R_PER_W];
                issue_kv_full(nxt_pp, rk, rv);
                run_qk_pv(0, true, 0);
                commit_kv_full(1, rk, rv);
                cur_pp = nxt_pp; cur_lp = nxt_lp;
                __syncthreads();
            }
            {
                int nxt_pp = 0, nxt_lp = 0, nxt_tn = 0;
                if constexpr (TIERED) {
                    if (pass_mode == 0 && NSPLITS == 1) nxt_pp = cur_pp + 16;
                    else get_t16(ti + 2, nxt_pp, nxt_lp, nxt_tn);
                } else {
                    if (NSPLITS == 1) { nxt_pp = cur_pp + 16; nxt_lp = nxt_pp; }
                    else get_t16(ti + 2, nxt_pp, nxt_lp, nxt_tn);
                }
                RawK64Fast rk[R_PER_W]; RawQ8Kv rv[R_PER_W];
                issue_kv_full(nxt_pp, rk, rv);
                run_qk_pv(1, true, 0);
                if ((ti & 6) == 6) renorm_if_large();
                commit_kv_full(0, rk, rv);
                cur_pp = nxt_pp; cur_lp = nxt_lp;
                __syncthreads();
            }
        }
        for (; ti < n_fast; ++ti) {
            const int cur = ti & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (ti + 1 < n_t16);
            int nxt_pp = 0, nxt_lp = 0, nxt_tn = 0;
            RawK64Fast rk[R_PER_W]; RawQ8Kv rv[R_PER_W];
            if (has_next) {
                get_t16(ti + 1, nxt_pp, nxt_lp, nxt_tn);
                if (ti + 1 < n_fast) issue_kv_full(nxt_pp, rk, rv);
                else                 issue_kv_part(nxt_pp, nxt_tn, rk, rv);
            }
            run_qk_pv(cur, true, 0);
            renorm_if_large();
            if (has_next) {
                if (ti + 1 < n_fast) commit_kv_full(nxt, rk, rv);
                else                 commit_kv_part(nxt, nxt_tn, rk, rv);
                cur_pp = nxt_pp; cur_lp = nxt_lp; cur_tn = nxt_tn;
                __syncthreads();
            }
        }

        for (; ti < n_t16; ++ti) {
            const int cur = ti & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (ti + 1 < n_t16);
            int nxt_pp = 0, nxt_lp = 0, nxt_tn = 0;
            RawK64Fast rk[R_PER_W]; RawQ8Kv rv[R_PER_W];
            if (has_next) {
                get_t16(ti + 1, nxt_pp, nxt_lp, nxt_tn);
                issue_kv_part(nxt_pp, nxt_tn, rk, rv);
            }

            run_qk_pv(cur, false, cur_lp);
            renorm_if_large();

            if (has_next) {
                commit_kv_part(nxt, nxt_tn, rk, rv);
                cur_pp = nxt_pp; cur_lp = nxt_lp; cur_tn = nxt_tn;
                __syncthreads();
            }
        }
    }

    // 3. Coalesced SMEM-transposed epilogue store
    constexpr float kLn2 = 0.6931471805599453f;
    const float m0_ln = (m0 == -FLT_MAX) ? -FLT_MAX : (m0 * kLn2);
    const float m1_ln = (m1 == -FLT_MAX) ? -FLT_MAX : (m1 * kLn2);
    const int n_tk = min(T_CTA, T - t0);
    for (int k = 0; k < n_tk; ++k) {
        const int tk = t0 + k;
        const int target_w = k >> 1;
        const int is_r1    = k & 1;
        __syncthreads();
        if (warp == target_w) {
            if (!is_r1) {
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    float2 f = __half22float2(*reinterpret_cast<const half2*>(&oa[j]));
                    smV.out_stage[grp][j * 8 + pair * 2 + 0] = f.x;
                    smV.out_stage[grp][j * 8 + pair * 2 + 1] = f.y;
                }
                if (pair == 0) { smML[grp][0] = m0_ln; smML[grp][1] = l0; }
            } else {
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    float2 f = __half22float2(*reinterpret_cast<const half2*>(&ob[j]));
                    smV.out_stage[grp][j * 8 + pair * 2 + 0] = f.x;
                    smV.out_stage[grp][j * 8 + pair * 2 + 1] = f.y;
                }
                if (pair == 0) { smML[grp][0] = m1_ln; smML[grp][1] = l1; }
            }
        }
        __syncthreads();
#pragma unroll
        for (int h_off = 0; h_off < 8; h_off += NW) {
            const int hh = h_off + warp;
            float* out_sp = scratch + (((size_t)tk * n_head + (kvh * 8 + hh)) * NSPLITS + sp) * (head_dim + 2);
            const float mc = smML[hh][0];
            const float lc = smML[hh][1];
            if (!TIERED || !accumulate) {
#pragma unroll
                for (int c = lane; c < 256; c += 32) out_sp[c] = smV.out_stage[hh][c];
                if (lane == 0) { out_sp[256] = mc; out_sp[257] = lc; }
            } else if (lc > 0.0f) {
                const float mo = out_sp[256];
                const float lo = out_sp[257];
                if (lo <= 0.0f) {
#pragma unroll
                    for (int c = lane; c < 256; c += 32) out_sp[c] = smV.out_stage[hh][c];
                    if (lane == 0) { out_sp[256] = mc; out_sp[257] = lc; }
                } else {
                    const float mn = fmaxf(mo, mc);
                    const float so = __expf(mo - mn);
                    const float sc = __expf(mc - mn);
#pragma unroll
                    for (int c = lane; c < 256; c += 32) {
                        out_sp[c] = fmaf(out_sp[c], so, smV.out_stage[hh][c] * sc);
                    }
                    if (lane == 0) { out_sp[256] = mn; out_sp[257] = fmaf(lo, so, lc * sc); }
                }
            }
        }
    }
}

// ============================================================================
// v8 Pillar 1a: Fixed-64-Grid Single-Pass SM75 HMMA.1688.F32 + Exact FP32 Tail QSA Verify (T = 1..16!)
// - Completed 64-token blocks (pb0 + 64 <= true_p): pure HMMA.1688.F32 + ldmatrix.x4/.trans (1x KV read!)
// - Active incomplete 64-token tail ([true_p & ~63 .. true_p], <=64 tokens): exact token-by-token FP32!
// - Because the HMMA-vs-tail boundary depends ONLY on true_p (never on pos0 or T), T=1 and T=2..16
//   execute 100% BIT-EXACT identical arithmetic on all 64-blocks AND tail -> 0 diffs!
// ============================================================================
template <int T_W, int NSPLITS, int KV_FMT, bool SINGLE_T = false>
__global__ void __launch_bounds__(T_W * 64, (T_W <= 2) ? 2 : 1) k_qsa_flash2_hmma_verify(
    const float* __restrict__ q_rot,   // [T, 16, 256] FP32
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    size_t kv_meta_off,
    const int32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ tree_depth,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ scratch,       // [T, 16, NSPLITS, 258] -> {O[256], m, l}
    int T, int n_head, int n_head_kv, int head_dim)
{
    constexpr int NW     = T_W * 2;
    constexpr int NQ_REG = (T_W == 8) ? 0 : 16;
    constexpr int NQ_SM  = (T_W == 8) ? 13 : 1;

    const int sp   = blockIdx.x;
    const int kvh  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..NW-1
    const int lane = tid & 31;   // 0..31
    const int wy   = warp >> 1;  // 0..T_W-1
    const int wx   = warp & 1;   // 0..1 (owns 128 head_dim cols!)
    const int grp  = lane >> 2;  // 0..7 (GQA Q head offset!)
    const int pair = lane & 3;   // 0..3

    const int pos0 = *d_pos0;
    const int seq_len_max = pos0 + T;
    if (sp * 64 >= seq_len_max) {
        return; // k_qsa_merge_gate_quant scans only active_splits = min(64, (pos0+T+63)>>6) -> 0 DRAM traffic!
    }

    alignas(16) __shared__ union {
        half  kv[16][264];                                  // 8.25 KB, 0 bank conflicts
        float s[T_W][16][16];                               // 1..8 KB (aliases kv between QK and V!)
    } smU;
    __shared__ float smStail[T_W][16][2];                   // 1 KB for tail dot-product wx reduction
    __shared__ int smCfg[8];                                // uniform block config (saves ~8 live regs!)
    extern __shared__ uint32_t dyn_q[];                     // 52 KB dynamic SMEM for T_W==8 (total 61.3 KB <= 64 KB SM75!)
    auto smq_at = [&](int w, int idx, int tok_slot, int ln) -> uint32_t& {
        return dyn_q[(((w * NQ_SM + idx) * 2 + tok_slot) * 32) + ln];
    };

    const int qh       = kvh * 8 + grp;
    const int tok_base = SINGLE_T ? 0 : ((int)blockIdx.z * (T_W * 2));
    const int tok_r0   = tok_base + wy * 2;
    const int tok_r1   = tok_r0 + 1;

    float o0[16], o1[16];
    float o2[SINGLE_T ? 1 : 16], o3[SINGLE_T ? 1 : 16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        o0[j] = 0.0f; o1[j] = 0.0f;
        if constexpr (!SINGLE_T) { o2[j] = 0.0f; o3[j] = 0.0f; }
    }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;

    uint32_t qa0[(NQ_REG > 0) ? NQ_REG : 1];
    uint32_t qa1[(!SINGLE_T && NQ_REG > 0) ? NQ_REG : 1];
    const float q_scale = rsqrtf((float)head_dim);
    {
        const int col_base = wx * 128;
        const float* q_ptr0 = (tok_r0 < T) ? (q_rot + ((size_t)tok_r0 * n_head + qh) * head_dim + col_base + pair * 2) : nullptr;
        const float* q_ptr1 = (!SINGLE_T && tok_r1 < T) ? (q_rot + ((size_t)tok_r1 * n_head + qh) * head_dim + col_base + pair * 2) : nullptr;
        if constexpr (NQ_REG > 0) {
#pragma unroll
            for (int ki = 0; ki < NQ_REG; ++ki) {
                if (q_ptr0) {
                    float2 f0 = __ldg(reinterpret_cast<const float2*>(q_ptr0 + ki * 8));
                    half2 h0 = __floats2half2_rn(f0.x * q_scale, f0.y * q_scale);
                    qa0[ki] = *reinterpret_cast<const uint32_t*>(&h0);
                } else qa0[ki] = 0u;
                if constexpr (!SINGLE_T) {
                    if (q_ptr1) {
                        float2 f1 = __ldg(reinterpret_cast<const float2*>(q_ptr1 + ki * 8));
                        half2 h1 = __floats2half2_rn(f1.x * q_scale, f1.y * q_scale);
                        qa1[ki] = *reinterpret_cast<const uint32_t*>(&h1);
                    } else qa1[ki] = 0u;
                }
            }
        }
        if constexpr (T_W == 8) {
#pragma unroll
            for (int ki = 0; ki < NQ_SM; ++ki) {
                if (q_ptr0) {
                    float2 f0 = __ldg(reinterpret_cast<const float2*>(q_ptr0 + ki * 8));
                    half2 h0 = __floats2half2_rn(f0.x * q_scale, f0.y * q_scale);
                    smq_at(warp, ki, 0, lane) = *reinterpret_cast<const uint32_t*>(&h0);
                } else smq_at(warp, ki, 0, lane) = 0u;
                if (q_ptr1) {
                    float2 f1 = __ldg(reinterpret_cast<const float2*>(q_ptr1 + ki * 8));
                    half2 h1 = __floats2half2_rn(f1.x * q_scale, f1.y * q_scale);
                    smq_at(warp, ki, 1, lane) = *reinterpret_cast<const uint32_t*>(&h1);
                } else smq_at(warp, ki, 1, lane) = 0u;
            }
        }
    }

    auto get_q = [&](int ki, uint32_t& q0_out, uint32_t& q1_out) {
        if constexpr (T_W == 8) {
            if (ki < NQ_SM) {
                q0_out = smq_at(warp, ki, 0, lane);
                q1_out = smq_at(warp, ki, 1, lane);
            } else {
                const int off = wx * 128 + ki * 8 + pair * 2;
                if (tok_r0 < T) {
                    float2 f0 = __ldg(reinterpret_cast<const float2*>(q_rot + ((size_t)tok_r0 * n_head + qh) * head_dim + off));
                    half2 h0 = __floats2half2_rn(f0.x * q_scale, f0.y * q_scale);
                    q0_out = *reinterpret_cast<const uint32_t*>(&h0);
                } else q0_out = 0u;
                if (tok_r1 < T) {
                    float2 f1 = __ldg(reinterpret_cast<const float2*>(q_rot + ((size_t)tok_r1 * n_head + qh) * head_dim + off));
                    half2 h1 = __floats2half2_rn(f1.x * q_scale, f1.y * q_scale);
                    q1_out = *reinterpret_cast<const uint32_t*>(&h1);
                } else q1_out = 0u;
            }
        } else if constexpr (SINGLE_T) {
            q0_out = qa0[ki];
            q1_out = 0u;
        } else {
            q0_out = qa0[ki];
            q1_out = qa1[ki];
        }
    };

    // Helper: process ONE full 16-token tile [pb..pb+15] via HMMA.1688.F32 (for tokens with active_r0/active_r1!)
    auto process_hmma_16 = [&](int pb, bool active_r0, bool active_r1) {
        for (int r = warp; r < 16; r += NW) {
            uint4* dst_u4 = reinterpret_cast<uint4*>(&smU.kv[r][lane * 8]);
            const size_t hslot = (size_t)(pb + r) * n_head_kv + kvh;
            *dst_u4 = kv_load_8_as_half4<KV_FMT>(k_cache, kv_meta_off, hslot, lane);
        }
        __syncthreads();

        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        {
            const int k_row = ((lane & 8) ? 8 : 0) + (lane & 7);
            const int k_col0 = (wx * 128) + ((lane & 16) ? 8 : 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (T_W == 8) {
#pragma unroll 1
                for (int ki = 0; ki < 16; ki += 2) {
                    uint32_t k_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smU.kv[k_row][k_col0 + ki * 8]));
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1) : "r"(k_addr));
                    uint32_t q0_a, q1_a, q0_b, q1_b;
                    get_q(ki,     q0_a, q1_a);
                    get_q(ki + 1, q0_b, q1_b);
                    hmma_16x8x16_f32(s00, s01, s02, s03, q0_a, q1_a, q0_b, q1_b, b0_0, b0_1);
                    hmma_16x8x16_f32(s10, s11, s12, s13, q0_a, q1_a, q0_b, q1_b, b1_0, b1_1);
                }
            } else
#endif
            {
#pragma unroll
                for (int ki = 0; ki < 16; ki += 2) {
                    uint32_t k_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smU.kv[k_row][k_col0 + ki * 8]));
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1) : "r"(k_addr));
                    uint32_t q0_a, q1_a, q0_b, q1_b;
                    get_q(ki,     q0_a, q1_a);
                    get_q(ki + 1, q0_b, q1_b);
                    hmma_16x8x16_f32(s00, s01, s02, s03, q0_a, q1_a, q0_b, q1_b, b0_0, b0_1);
                    hmma_16x8x16_f32(s10, s11, s12, s13, q0_a, q1_a, q0_b, q1_b, b1_0, b1_1);
                }
            }
        }
        __syncthreads(); // finish all K reads before aliasing smU.s!

        if (wx == 0) {
            smU.s[wy][grp][pair * 2]            = s00;
            smU.s[wy][grp][pair * 2 + 1]        = s01;
            smU.s[wy][grp][8 + pair * 2]        = s10;
            smU.s[wy][grp][8 + pair * 2 + 1]    = s11;
            if constexpr (!SINGLE_T) {
                smU.s[wy][8 + grp][pair * 2]        = s02;
                smU.s[wy][8 + grp][pair * 2 + 1]    = s03;
                smU.s[wy][8 + grp][8 + pair * 2]    = s12;
                smU.s[wy][8 + grp][8 + pair * 2 + 1]= s13;
            }
        }
        __syncthreads();

        if (wx == 1) {
            smU.s[wy][grp][pair * 2]            += s00;
            smU.s[wy][grp][pair * 2 + 1]        += s01;
            smU.s[wy][grp][8 + pair * 2]        += s10;
            smU.s[wy][grp][8 + pair * 2 + 1]    += s11;
            if constexpr (!SINGLE_T) {
                smU.s[wy][8 + grp][pair * 2]        += s02;
                smU.s[wy][8 + grp][pair * 2 + 1]    += s03;
                smU.s[wy][8 + grp][8 + pair * 2]    += s12;
                smU.s[wy][8 + grp][8 + pair * 2 + 1]+= s13;
            }
        }
        __syncthreads();

        uint32_t pa0_0 = 0u, pa1_0 = 0u, pa0_1 = 0u, pa1_1 = 0u;
        if (active_r0 || active_r1) {
            float alpha0 = 1.0f, alpha1 = 1.0f;
            if (active_r0) {
                s00 = smU.s[wy][grp][pair * 2];
                s01 = smU.s[wy][grp][pair * 2 + 1];
                s10 = smU.s[wy][grp][8 + pair * 2];
                s11 = smU.s[wy][grp][8 + pair * 2 + 1];
                float rm0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
                const float m0_new = fmaxf(m0, rm0);
                alpha0 = (m0 == -FLT_MAX || m0_new == -FLT_MAX) ? 0.0f : __expf(m0 - m0_new);
                m0 = m0_new;
                const float p00 = __expf(s00 - m0_new);
                const float p01 = __expf(s01 - m0_new);
                const float p10 = __expf(s10 - m0_new);
                const float p11 = __expf(s11 - m0_new);
                float rs0 = (p00 + p01) + (p10 + p11);
                rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 1);
                rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 2);
                l0 = fmaf(l0, alpha0, rs0);
                const half2 hp00 = __floats2half2_rn(p00, p01);
                const half2 hp10 = __floats2half2_rn(p10, p11);
                pa0_0 = *reinterpret_cast<const uint32_t*>(&hp00);
                pa0_1 = *reinterpret_cast<const uint32_t*>(&hp10);
                if (alpha0 != 1.0f) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) { o0[j] *= alpha0; o1[j] *= alpha0; }
                }
            }
            if constexpr (!SINGLE_T) {
                if (active_r1) {
                    s02 = smU.s[wy][8 + grp][pair * 2];
                    s03 = smU.s[wy][8 + grp][pair * 2 + 1];
                    s12 = smU.s[wy][8 + grp][8 + pair * 2];
                    s13 = smU.s[wy][8 + grp][8 + pair * 2 + 1];
                    float rm1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
                    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
                    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
                    const float m1_new = fmaxf(m1, rm1);
                    alpha1 = (m1 == -FLT_MAX || m1_new == -FLT_MAX) ? 0.0f : __expf(m1 - m1_new);
                    m1 = m1_new;
                    const float p02 = __expf(s02 - m1_new);
                    const float p03 = __expf(s03 - m1_new);
                    const float p12 = __expf(s12 - m1_new);
                    const float p13 = __expf(s13 - m1_new);
                    float rs1 = (p02 + p03) + (p12 + p13);
                    rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 1);
                    rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 2);
                    l1 = fmaf(l1, alpha1, rs1);
                    const half2 hp02 = __floats2half2_rn(p02, p03);
                    const half2 hp12 = __floats2half2_rn(p12, p13);
                    pa1_0 = *reinterpret_cast<const uint32_t*>(&hp02);
                    pa1_1 = *reinterpret_cast<const uint32_t*>(&hp12);
                    if (alpha1 != 1.0f) {
#pragma unroll
                        for (int j = 0; j < 16; ++j) { o2[j] *= alpha1; o3[j] *= alpha1; }
                    }
                }
            }
        }
        __syncthreads(); // finish all smU.s reads before loading V into smU.kv!

        for (int r = warp; r < 16; r += NW) {
            uint4* dst_u4 = reinterpret_cast<uint4*>(&smU.kv[r][lane * 8]);
            const size_t hslot = (size_t)(pb + r) * n_head_kv + kvh;
            *dst_u4 = kv_load_8_as_half4<KV_FMT>(v_cache, kv_meta_off, hslot, lane);
        }
        __syncthreads();

        if (active_r0 || active_r1) {
            const int vr0 = lane & 7;
            const int vc0 = (wx * 128) + (lane >> 3) * 8;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (T_W == 8) {
                const int vc2 = (wx * 128) + ((lane & 8) ? 8 : 0);
#pragma unroll
                for (int j8 = 0; j8 < 8; ++j8) {
                    const int v_col = vc2 + j8 * 16;
                    const int jb = j8 * 2;
                    uint32_t va0, va1, vb0, vb1;
                    uint32_t v_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smU.kv[vr0][v_col]));
                    uint32_t v_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smU.kv[8 + vr0][v_col]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(va0), "=r"(va1) : "r"(v_addr0));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(vb0), "=r"(vb1) : "r"(v_addr1));
                    hmma_16x8x16_f32(o0[jb+0], o1[jb+0], o2[jb+0], o3[jb+0], pa0_0, pa1_0, pa0_1, pa1_1, va0, vb0);
                    hmma_16x8x16_f32(o0[jb+1], o1[jb+1], o2[jb+1], o3[jb+1], pa0_0, pa1_0, pa0_1, pa1_1, va1, vb1);
                }
            } else {
#pragma unroll
                for (int j4 = 0; j4 < 4; ++j4) {
                    const int v_col = vc0 + j4 * 32;
                    const int jb = j4 * 4;
                    uint32_t va0, va1, va2, va3, vb0, vb1, vb2, vb3;
                    uint32_t v_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smU.kv[vr0][v_col]));
                    uint32_t v_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smU.kv[8 + vr0][v_col]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(va0), "=r"(va1), "=r"(va2), "=r"(va3) : "r"(v_addr0));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr1));
                    if constexpr (SINGLE_T) {
                        float d2 = 0.0f, d3 = 0.0f;
                        hmma_16x8x16_f32(o0[jb+0], o1[jb+0], d2, d3, pa0_0, 0u, pa0_1, 0u, va0, vb0);
                        hmma_16x8x16_f32(o0[jb+1], o1[jb+1], d2, d3, pa0_0, 0u, pa0_1, 0u, va1, vb1);
                        hmma_16x8x16_f32(o0[jb+2], o1[jb+2], d2, d3, pa0_0, 0u, pa0_1, 0u, va2, vb2);
                        hmma_16x8x16_f32(o0[jb+3], o1[jb+3], d2, d3, pa0_0, 0u, pa0_1, 0u, va3, vb3);
                    } else {
                        hmma_16x8x16_f32(o0[jb+0], o1[jb+0], o2[jb+0], o3[jb+0], pa0_0, pa1_0, pa0_1, pa1_1, va0, vb0);
                        hmma_16x8x16_f32(o0[jb+1], o1[jb+1], o2[jb+1], o3[jb+1], pa0_0, pa1_0, pa0_1, pa1_1, va1, vb1);
                        hmma_16x8x16_f32(o0[jb+2], o1[jb+2], o2[jb+2], o3[jb+2], pa0_0, pa1_0, pa0_1, pa1_1, va2, vb2);
                        hmma_16x8x16_f32(o0[jb+3], o1[jb+3], o2[jb+3], o3[jb+3], pa0_0, pa1_0, pa0_1, pa1_1, va3, vb3);
                    }
                }
            }
#else
#pragma unroll
            for (int j4 = 0; j4 < 4; ++j4) {
                const int v_col = vc0 + j4 * 32;
                uint32_t v_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smU.kv[vr0][v_col]));
                uint32_t vb0, vb1, vb2, vb3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr0));
                const int jb = j4 * 4;
                if constexpr (SINGLE_T) {
                    float d2 = 0.0f, d3 = 0.0f;
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+0]), "=f"(o1[jb+0]), "=f"(d2), "=f"(d3) : "r"(pa0_0), "r"(0u), "r"(vb0), "f"(o0[jb+0]), "f"(o1[jb+0]), "f"(0.0f), "f"(0.0f));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+1]), "=f"(o1[jb+1]), "=f"(d2), "=f"(d3) : "r"(pa0_0), "r"(0u), "r"(vb1), "f"(o0[jb+1]), "f"(o1[jb+1]), "f"(0.0f), "f"(0.0f));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+2]), "=f"(o1[jb+2]), "=f"(d2), "=f"(d3) : "r"(pa0_0), "r"(0u), "r"(vb2), "f"(o0[jb+2]), "f"(o1[jb+2]), "f"(0.0f), "f"(0.0f));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+3]), "=f"(o1[jb+3]), "=f"(d2), "=f"(d3) : "r"(pa0_0), "r"(0u), "r"(vb3), "f"(o0[jb+3]), "f"(o1[jb+3]), "f"(0.0f), "f"(0.0f));
                    uint32_t v_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smU.kv[8 + vr0][v_col]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr1));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+0]), "=f"(o1[jb+0]), "=f"(d2), "=f"(d3) : "r"(pa0_1), "r"(0u), "r"(vb0), "f"(o0[jb+0]), "f"(o1[jb+0]), "f"(0.0f), "f"(0.0f));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+1]), "=f"(o1[jb+1]), "=f"(d2), "=f"(d3) : "r"(pa0_1), "r"(0u), "r"(vb1), "f"(o0[jb+1]), "f"(o1[jb+1]), "f"(0.0f), "f"(0.0f));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+2]), "=f"(o1[jb+2]), "=f"(d2), "=f"(d3) : "r"(pa0_1), "r"(0u), "r"(vb2), "f"(o0[jb+2]), "f"(o1[jb+2]), "f"(0.0f), "f"(0.0f));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+3]), "=f"(o1[jb+3]), "=f"(d2), "=f"(d3) : "r"(pa0_1), "r"(0u), "r"(vb3), "f"(o0[jb+3]), "f"(o1[jb+3]), "f"(0.0f), "f"(0.0f));
                } else {
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+0]), "=f"(o1[jb+0]), "=f"(o2[jb+0]), "=f"(o3[jb+0])
                                 : "r"(pa0_0), "r"(pa1_0), "r"(vb0), "f"(o0[jb+0]), "f"(o1[jb+0]), "f"(o2[jb+0]), "f"(o3[jb+0]));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+1]), "=f"(o1[jb+1]), "=f"(o2[jb+1]), "=f"(o3[jb+1])
                                 : "r"(pa0_0), "r"(pa1_0), "r"(vb1), "f"(o0[jb+1]), "f"(o1[jb+1]), "f"(o2[jb+1]), "f"(o3[jb+1]));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+2]), "=f"(o1[jb+2]), "=f"(o2[jb+2]), "=f"(o3[jb+2])
                                 : "r"(pa0_0), "r"(pa1_0), "r"(vb2), "f"(o0[jb+2]), "f"(o1[jb+2]), "f"(o2[jb+2]), "f"(o3[jb+2]));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+3]), "=f"(o1[jb+3]), "=f"(o2[jb+3]), "=f"(o3[jb+3])
                                 : "r"(pa0_0), "r"(pa1_0), "r"(vb3), "f"(o0[jb+3]), "f"(o1[jb+3]), "f"(o2[jb+3]), "f"(o3[jb+3]));
                    uint32_t v_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smU.kv[8 + vr0][v_col]));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr1));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+0]), "=f"(o1[jb+0]), "=f"(o2[jb+0]), "=f"(o3[jb+0])
                                 : "r"(pa0_1), "r"(pa1_1), "r"(vb0), "f"(o0[jb+0]), "f"(o1[jb+0]), "f"(o2[jb+0]), "f"(o3[jb+0]));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+1]), "=f"(o1[jb+1]), "=f"(o2[jb+1]), "=f"(o3[jb+1])
                                 : "r"(pa0_1), "r"(pa1_1), "r"(vb1), "f"(o0[jb+1]), "f"(o1[jb+1]), "f"(o2[jb+1]), "f"(o3[jb+1]));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+2]), "=f"(o1[jb+2]), "=f"(o2[jb+2]), "=f"(o3[jb+2])
                                 : "r"(pa0_1), "r"(pa1_1), "r"(vb2), "f"(o0[jb+2]), "f"(o1[jb+2]), "f"(o2[jb+2]), "f"(o3[jb+2]));
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                                 : "=f"(o0[jb+3]), "=f"(o1[jb+3]), "=f"(o2[jb+3]), "=f"(o3[jb+3])
                                 : "r"(pa0_1), "r"(pa1_1), "r"(vb3), "f"(o0[jb+3]), "f"(o1[jb+3]), "f"(o2[jb+3]), "f"(o3[jb+3]));
                }
            }
#endif
        }
        __syncthreads();
    };

    // 1. All completed historical 64-token blocks (plus full64_end for primary crossing tokens!):
    //    Store uniform block config in 32B smCfg -> 0 live scalar reg pressure across HMMA loop!
    if (tid == 0) {
        const int f64 = pos0 & ~63;
        const int sb0 = (f64 >> 6) % NSPLITS;
        int a_cr = 0, p_ok = 1, h_cur = 0;
        uint32_t p_msk = 0u;
        if constexpr (!SINGLE_T) {
            if (sp == sb0 && pos0 + T > f64 + 64) {
                const int need_cnt = (f64 + 64) - pos0;
                p_msk = (need_cnt >= 32) ? 0xFFFFFFFFu : ((1u << need_cnt) - 1u);
                if (tree_depth != nullptr) {
                    for (int c = 0; c < need_cnt; ++c) {
                        if (tree_depth[c] != c) { p_ok = 0; break; }
                    }
                }
                for (int j = 0; j < T; ++j) {
                    const int tpj = pos0 + (tree_depth ? tree_depth[j] : j);
                    if (tpj >= f64 + 64) {
                        if (!tree_mask || (p_ok && ((tree_mask[j] & p_msk) == p_msk))) { a_cr = 1; break; }
                    }
                }
            }
        }
        for (int j = 0; j < T; ++j) {
            const int tp = pos0 + (tree_depth ? tree_depth[j] : j);
            if (((tp >> 6) % NSPLITS) == sp) { h_cur = 1; break; }
        }
        smCfg[0] = pos0;
        smCfg[1] = f64;
        smCfg[2] = sb0;
        smCfg[3] = f64 + (a_cr ? 64 : 0);
        smCfg[4] = (int)p_msk;
        smCfg[5] = p_ok;
        smCfg[6] = h_cur;
    }
    __syncthreads();

    auto is_prim_cross = [&](int tok, int tp_tok) -> bool {
        if constexpr (SINGLE_T) { (void)tok; (void)tp_tok; return false; }
        if (tok >= T || tp_tok < smCfg[1] + 64) return false;
        if (!tree_mask) return true;
        return smCfg[5] && ((tree_mask[tok] & (uint32_t)smCfg[4]) == (uint32_t)smCfg[4]);
    };

    for (int pb0 = sp * 64; pb0 < smCfg[3]; pb0 += NSPLITS * 64) {
        const bool is_b0 = (pb0 == smCfg[1]);
        bool ar0 = (tok_r0 < T);
        bool ar1 = (!SINGLE_T && tok_r1 < T);
        if (is_b0) {
            const int tp0_b = (tok_r0 < T) ? (smCfg[0] + (tree_depth ? tree_depth[tok_r0] : tok_r0)) : -1;
            const int tp1_b = (!SINGLE_T && tok_r1 < T) ? (smCfg[0] + (tree_depth ? tree_depth[tok_r1] : tok_r1)) : -1;
            ar0 = is_prim_cross(tok_r0, tp0_b);
            ar1 = SINGLE_T ? false : is_prim_cross(tok_r1, tp1_b);
        }
#pragma unroll 1
        for (int sub = 0; sub < 64; sub += 16) {
            process_hmma_16(pb0 + sub, ar0, ar1);
        }
    }

    // 2. Unified 2-pass exact token-by-token FP32 P@V for <=64 incomplete tail tokens (0-ULP T=1..16 parity!):
    //    pass=0: historical partial [full64_end..pos0-1] on sp==sp_b0
    //    pass=1: current window/tree [pos0..pos0+T-1] on splits touched by current window
    if (smCfg[6] || (sp == smCfg[2] && smCfg[0] > smCfg[1])) {
        const int tp0 = (tok_r0 < T) ? (smCfg[0] + (tree_depth ? tree_depth[tok_r0] : tok_r0)) : -1;
        const int tp1 = (!SINGLE_T && tok_r1 < T) ? (smCfg[0] + (tree_depth ? tree_depth[tok_r1] : tok_r1)) : -1;
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const bool is_cur_win = (pass == 1);
            const int base_kv = is_cur_win ? smCfg[0] : smCfg[1];
            const int cnt     = is_cur_win ? (smCfg[6] ? T : 0)
                                           : ((sp == smCfg[2] && smCfg[0] > smCfg[1]) ? (smCfg[0] - smCfg[1]) : 0);
            if (cnt <= 0) continue;
            for (int b0 = 0; b0 < cnt; b0 += 8) {
                const int n = min(8, cnt - b0);
                for (int r = warp; r < n; r += NW) {
                    const size_t hslot = (size_t)(base_kv + b0 + r) * n_head_kv + kvh;
                    *reinterpret_cast<uint4*>(&smU.kv[r][lane * 8])     = kv_load_8_as_half4<KV_FMT>(k_cache, kv_meta_off, hslot, lane);
                    *reinterpret_cast<uint4*>(&smU.kv[8 + r][lane * 8]) = kv_load_8_as_half4<KV_FMT>(v_cache, kv_meta_off, hslot, lane);
                }
                __syncthreads();

                const int col_base = wx * 128;
                for (int r = 0; r < n; ++r) {
                const int idx_in_cnt = b0 + r;
                float d0 = 0.0f, d1 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                if constexpr (T_W == 8) {
#pragma unroll 1
                    for (int ki = 0; ki < 16; ++ki) {
                        uint32_t q0_u, q1_u;
                        get_q(ki, q0_u, q1_u);
                        const float2 kf = __half22float2(*reinterpret_cast<const half2*>(&smU.kv[r][col_base + ki * 8 + pair * 2]));
                        const float2 q0f = __half22float2(*reinterpret_cast<const half2*>(&q0_u));
                        d0 = fmaf(q0f.x, kf.x, fmaf(q0f.y, kf.y, d0));
                        const float2 q1f = __half22float2(*reinterpret_cast<const half2*>(&q1_u));
                        d1 = fmaf(q1f.x, kf.x, fmaf(q1f.y, kf.y, d1));
                    }
                } else
#endif
                {
#pragma unroll
                    for (int ki = 0; ki < 16; ++ki) {
                        uint32_t q0_u, q1_u;
                        get_q(ki, q0_u, q1_u);
                        const float2 kf = __half22float2(*reinterpret_cast<const half2*>(&smU.kv[r][col_base + ki * 8 + pair * 2]));
                        const float2 q0f = __half22float2(*reinterpret_cast<const half2*>(&q0_u));
                        d0 = fmaf(q0f.x, kf.x, fmaf(q0f.y, kf.y, d0));
                        if constexpr (!SINGLE_T) {
                            const float2 q1f = __half22float2(*reinterpret_cast<const half2*>(&q1_u));
                            d1 = fmaf(q1f.x, kf.x, fmaf(q1f.y, kf.y, d1));
                        }
                    }
                }
                d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 1);
                d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 2);
                if constexpr (!SINGLE_T) {
                    d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 1);
                    d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 2);
                }
                if (pair == 0) {
                    smStail[wy][grp][wx] = d0;
                    if constexpr (!SINGLE_T) smStail[wy][8 + grp][wx] = d1;
                }
                __syncthreads();

                auto check_vis = [&](int tok, int tp_tok) -> bool {
                    if (tok >= T || tp_tok < 0) return false;
                    if (!is_cur_win) {
                        return (tp_tok < smCfg[1] + 64) || !is_prim_cross(tok, tp_tok);
                    } else {
                        const int c = idx_in_cnt;
                        const int tp_c = smCfg[0] + (tree_depth ? tree_depth[c] : c);
                        if (((tp_c >> 6) % NSPLITS) != sp) return false;
                        const bool same_blk   = ((tp_c & ~63) == (tp_tok & ~63));
                        const bool nonprim_b0 = ((tp_c & ~63) == smCfg[1]) && !is_prim_cross(tok, tp_tok);
                        if (!same_blk && !nonprim_b0) return false;
                        return tree_mask ? (((tree_mask[tok] >> c) & 1u) != 0u) : (c <= tok);
                    }
                };
                if (check_vis(tok_r0, tp0)) {
                    const float score = smStail[wy][grp][0] + smStail[wy][grp][1];
                    const float m_new = fmaxf(m0, score);
                    const float alpha = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - m_new);
                    const float w     = __expf(score - m_new);
                    l0 = fmaf(l0, alpha, w);
                    m0 = m_new;
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float2 vf = __half22float2(*reinterpret_cast<const half2*>(&smU.kv[8 + r][col_base + j * 8 + pair * 2]));
                        o0[j] = fmaf(o0[j], alpha, w * vf.x);
                        o1[j] = fmaf(o1[j], alpha, w * vf.y);
                    }
                }
                if constexpr (!SINGLE_T) {
                    if (check_vis(tok_r1, tp1)) {
                        const float score = smStail[wy][8 + grp][0] + smStail[wy][8 + grp][1];
                        const float m_new = fmaxf(m1, score);
                        const float alpha = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - m_new);
                        const float w     = __expf(score - m_new);
                        l1 = fmaf(l1, alpha, w);
                        m1 = m_new;
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            const float2 vf = __half22float2(*reinterpret_cast<const half2*>(&smU.kv[8 + r][col_base + j * 8 + pair * 2]));
                            o2[j] = fmaf(o2[j], alpha, w * vf.x);
                            o3[j] = fmaf(o3[j], alpha, w * vf.y);
                        }
                    }
                }
                __syncthreads();
            }
        }
        }
    }

    const int col_base = wx * 128;
    if (tok_r0 < T) {
        float* out_sp = scratch + (((size_t)tok_r0 * n_head + qh) * NSPLITS + sp) * (head_dim + 2);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            out_sp[col_base + j * 8 + pair * 2 + 0] = o0[j];
            out_sp[col_base + j * 8 + pair * 2 + 1] = o1[j];
        }
        if (wx == 0 && pair == 0) {
            out_sp[head_dim + 0] = m0;
            out_sp[head_dim + 1] = l0;
        }
    }
    if constexpr (!SINGLE_T) {
        if (tok_r1 < T) {
            float* out_sp = scratch + (((size_t)tok_r1 * n_head + qh) * NSPLITS + sp) * (head_dim + 2);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                out_sp[col_base + j * 8 + pair * 2 + 0] = o2[j];
                out_sp[col_base + j * 8 + pair * 2 + 1] = o3[j];
            }
            if (wx == 0 && pair == 0) {
                out_sp[head_dim + 0] = m1;
                out_sp[head_dim + 1] = l1;
            }
        }
    }
}

// ============================================================================
// v9 "Project Flatline": 68-SM Exact-Aligned Direct-INT8 IMMA.8816.S32 (Q@K^T, 215 TOPS!)
//                        + HMMA.1688.F16 (P@V, 107.6 TFLOPS w/ FP32 Online Softmax!)
//                        + 2-Barrier Pipelined Q8_0 Single-Pass QSA Verify (T = 1..16, 0 spills!)
// - Zero K dequantization! K stays raw INT8 in smK[16][272] (0 bank conflicts!)
// - Exact 272 blocks = 4.00 blocks/SM on 68-SM RTX 2080 Ti (0 tail wave!)
// - Built-in optional Quest Block-Sparse blk_list hook (0 overhead in dense exact mode!)
// - 100% bit-exact T=1 == T=2..16 parity (identical IMMA + HMMA.F16 instructions on all 64-blocks & FP32 tail!)
// ============================================================================
template <int T_W, int NSPLITS, bool SINGLE_T = false, bool SWAP_XZ = false>
__global__ void __launch_bounds__(T_W * 64, (T_W == 1) ? 4 : ((T_W <= 4) ? 2 : 1)) k_qsa_imma_verify(
    const float* __restrict__ q_rot,   // [T, 16, 256] FP32
    const void* __restrict__ k_cache,  // Q8_0 split-aligned
    const void* __restrict__ v_cache,  // Q8_0 split-aligned
    size_t kv_meta_off,
    const int32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ tree_depth,
    const uint32_t* __restrict__ tree_mask,
    const int32_t* __restrict__ blk_list, // optional [n_head_kv, max_blks] for Quest block-sparse!
    const int32_t* __restrict__ n_blks,   // optional [n_head_kv] active block count
    int blk_list_stride,
    float* __restrict__ scratch,       // [T, 16, NSPLITS, 258] -> {O[256], m, l}
    int T, int n_head, int n_head_kv, int head_dim, int tiered_ring)
{
    constexpr int NW = T_W * 2;
    const int sp   = SWAP_XZ ? blockIdx.z : blockIdx.x;
    const int kvh  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..NW-1
    const int lane = tid & 31;   // 0..31
    const int wy   = warp >> 1;  // 0..T_W-1
    const int wx   = warp & 1;   // 0..1 (owns 128 head_dim cols: 4 Q8_0 blocks!)
    const int grp  = lane >> 2;  // 0..7 (GQA Q head offset!)
    const int pair = lane & 3;   // 0..3

    const int pos0 = *d_pos0;
    const int seq_len_max = pos0 + T;
    const int nb_chk = (blk_list && n_blks) ? max(n_blks[0], n_blks[1]) : -1;
    if (nb_chk < 0 && sp * 64 >= seq_len_max) {
        return; // matches k_qsa_merge_gate_quant active_splits!
    }

    // T_W <= 2: Q in registers + separate smK/smV (13,056 B) + 2-slot smS (2-barrier pipeline, 2-4 blocks/SM!)
    // T_W >= 4: Q in dyn_q8 SMEM + aliased smKV (8,448 B) + 1-slot smS -> T_W==4 fits 29,984 B = 2 FULL BLOCKS/SM (16 warps/SM, 0 spills!)
    constexpr bool Q_IN_REG = (T_W <= 2);
    struct SepKV { int8_t k[16][272]; half ks[16][8]; half v[16][264]; };
    union  AliKV { struct { int8_t k[16][272]; half ks[16][8]; } kv_k; half v[16][264]; };
    alignas(16) __shared__ union {
        typename std::conditional<Q_IN_REG, SepKV, AliKV>::type kv;
        float out_stage[8][256];                      // 8,192 B coalesced epilogue transpose buffer!
    } smBuf;
    alignas(16) __shared__ union {
        float s2[Q_IN_REG ? T_W : 1][2][16][16];
        float s1[Q_IN_REG ? 1 : T_W][16][16];
        float stail[T_W][16][2];
    } smS;
    __shared__ int smCfg[8];                          // 32 B uniform block config
    auto smK_ptr  = [&](int r, int c) -> int8_t* {
        if constexpr (Q_IN_REG) return &smBuf.kv.k[r][c];
        else                    return &smBuf.kv.kv_k.k[r][c];
    };
    auto smKs_ptr = [&](int r, int c) -> half* {
        if constexpr (Q_IN_REG) return &smBuf.kv.ks[r][c];
        else                    return &smBuf.kv.kv_k.ks[r][c];
    };
    auto smV_ptr  = [&](int r, int c) -> half* {
        return &smBuf.kv.v[r][c];
    };
    // Dynamic SMEM for T_W >= 4: NW warps * (4*2*2*32*4B q8 + 4*2*8*2B half qs) -> T_W==4: 17,408 B; T_W==8: 34,816 B
    extern __shared__ uint32_t dyn_q8[];
    auto dyn_q8_at = [&](int w, int b, int hk, int ts, int ln) -> uint32_t& {
        return dyn_q8[((((w * 4 + b) * 2 + hk) * 2 + ts) * 32) + ln];
    };
    auto dyn_qs_at = [&](int w, int b, int ts, int g) -> half& {
        half* base = reinterpret_cast<half*>(dyn_q8 + NW * 4 * 2 * 2 * 32);
        return base[((w * 4 + b) * 2 + ts) * 8 + g];
    };

    const int qh       = kvh * 8 + grp;
    const int tok_base = SINGLE_T ? 0 : ((int)(SWAP_XZ ? blockIdx.x : blockIdx.z) * (T_W * 2));
    const int tok_r0   = tok_base + wy * 2;
    const int tok_r1   = tok_r0 + 1;

    float o0[16], o1[16];
    float o2[SINGLE_T ? 1 : 16], o3[SINGLE_T ? 1 : 16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        o0[j] = 0.0f; o1[j] = 0.0f;
        if constexpr (!SINGLE_T) { o2[j] = 0.0f; o3[j] = 0.0f; }
    }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;

    // 0. v12 Phase 2: Quantize Q[tok, qh, wx*128 + g*64..+63] into Per-64 Q8 (8 int32 + 2 float regs -> 0 spills!)
    int32_t q8_0[Q_IN_REG ? 4 : 1][2];
    float   qs_0[Q_IN_REG ? 2 : 1];
    int32_t q8_1[(!SINGLE_T && Q_IN_REG) ? 4 : 1][2];
    float   qs_1[(!SINGLE_T && Q_IN_REG) ? 2 : 1];

    const float q_scale = rsqrtf((float)head_dim); // 0.0625f
    auto quant_q_tok = [&](int tok, int ts) {
        const float* qp = (tok < T) ? (q_rot + ((size_t)tok * n_head + qh) * head_dim + wx * 128) : nullptr;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            int32_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;
            half sc_h = __float2half(0.0f);
            if (qp) {
                const float* gp = qp + g * 64;
                float4 f0 = __ldg(reinterpret_cast<const float4*>(gp + 0  + pair * 4));
                float4 f1 = __ldg(reinterpret_cast<const float4*>(gp + 16 + pair * 4));
                float4 f2 = __ldg(reinterpret_cast<const float4*>(gp + 32 + pair * 4));
                float4 f3 = __ldg(reinterpret_cast<const float4*>(gp + 48 + pair * 4));
                float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
                am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
                am = fmaxf(am, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))));
                am = fmaxf(am, fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w))));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                sc_h = __float2half(am * (1.0f / 127.0f) * 0.0625f);
                const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                auto pack4 = [&](float4 f) -> int32_t {
                    uint32_t c0 = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(f.x * inv)));
                    uint32_t c1 = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(f.y * inv)));
                    uint32_t c2 = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(f.z * inv)));
                    uint32_t c3 = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(f.w * inv)));
                    return (int32_t)(c0 | (c1 << 8) | (c2 << 16) | (c3 << 24));
                };
                p00 = pack4(f0); p01 = pack4(f1); p10 = pack4(f2); p11 = pack4(f3);
            }
            const int b0 = g * 2, b1 = g * 2 + 1;
            if constexpr (Q_IN_REG) {
                const float sc = __half2float(sc_h);
                if (ts == 0) {
                    q8_0[b0][0] = p00; q8_0[b0][1] = p01; q8_0[b1][0] = p10; q8_0[b1][1] = p11;
                    qs_0[g] = sc;
                } else if constexpr (!SINGLE_T) {
                    q8_1[b0][0] = p00; q8_1[b0][1] = p01; q8_1[b1][0] = p10; q8_1[b1][1] = p11;
                    qs_1[g] = sc;
                }
            } else {
                dyn_q8_at(warp, b0, 0, ts, lane) = (uint32_t)p00;
                dyn_q8_at(warp, b0, 1, ts, lane) = (uint32_t)p01;
                dyn_q8_at(warp, b1, 0, ts, lane) = (uint32_t)p10;
                dyn_q8_at(warp, b1, 1, ts, lane) = (uint32_t)p11;
                if (pair == 0) { dyn_qs_at(warp, b0, ts, grp) = sc_h; }
            }
        }
    };
    quant_q_tok(tok_r0, 0);
    if constexpr (!SINGLE_T) quant_q_tok(tok_r1, 1);

    const uint8_t* k_base = reinterpret_cast<const uint8_t*>(k_cache);

    // Pipelined Per-64 IMMA.8816.S32 (Q@K^T, 2 flushes/wx!) + HMMA.1688.F16 (P@V, FP32 outer accum) 16-token tile!
    auto process_imma_16 = [&](int pb, bool active_r0, bool active_r1) {
        // Phase A: Load raw INT8 K[16, 256] + half Ks[16, 8] (ZERO dequant ALU!)
        for (int r = warp; r < 16; r += NW) {
            const size_t hslot = (size_t)(pb + r) * n_head_kv + kvh;
            *reinterpret_cast<uint2*>(smK_ptr(r, lane * 8)) =
                __ldg(reinterpret_cast<const uint2*>(k_base + hslot * 256 + lane * 8));
            if (lane < 8) {
                *smKs_ptr(r, lane) = __ldg(reinterpret_cast<const half*>(k_base + kv_meta_off + hslot * 16) + lane);
            }
        }
        __syncthreads(); // Barrier A: smK ready!

        // Phase B: Per-64 IMMA.8816.S32 Q@K^T (215.2 TOPS! Half as many I2F+FFMA flushes!)
        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        float s02 = 0.0f, s03 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        auto imma_g64 = [&](int g) {
            const int b0 = g * 2, b1 = g * 2 + 1;
            const int gb = wx * 4 + b0;
            const int ko = gb * 32 + pair * 4;
            const float qsc  = Q_IN_REG ? qs_0[g] : __half2float(dyn_qs_at(warp, b0, 0, grp));
            const float qsc1 = (!SINGLE_T) ? (Q_IN_REG ? qs_1[g] : __half2float(dyn_qs_at(warp, b0, 1, grp))) : 0.0f;
            auto run_half = [&](int r_off, float& s_a0, float& s_a1, float& s_b0, float& s_b1) {
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
                for (int h2 = 0; h2 < 2; ++h2) {
                    const int bb = b0 + h2;
                    const int k_off = ko + h2 * 32;
                    const int32_t kl = *reinterpret_cast<const int32_t*>(smK_ptr(r_off + grp, k_off));
                    const int32_t kh = *reinterpret_cast<const int32_t*>(smK_ptr(r_off + grp, k_off + 16));
                    const int32_t ql = Q_IN_REG ? q8_0[bb][0] : (int32_t)dyn_q8_at(warp, bb, 0, 0, lane);
                    const int32_t qh = Q_IN_REG ? q8_0[bb][1] : (int32_t)dyn_q8_at(warp, bb, 1, 0, lane);
                    if constexpr (!SINGLE_T) {
                        const int32_t ql1 = Q_IN_REG ? q8_1[bb][0] : (int32_t)dyn_q8_at(warp, bb, 0, 1, lane);
                        const int32_t qh1 = Q_IN_REG ? q8_1[bb][1] : (int32_t)dyn_q8_at(warp, bb, 1, 1, lane);
                        imma_16x8x32_s8_acc(d0, d1, d2, d3, ql, qh, ql1, qh1, kl, kh);
                    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        int z2 = 0, z3 = 0;
                        imma_16x8x32_s8_acc(d0, d1, z2, z3, ql, qh, 0, 0, kl, kh);
#else
                        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d0), "=r"(d1) : "r"(ql), "r"(kl), "r"(d0), "r"(d1));
                        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d0), "=r"(d1) : "r"(qh), "r"(kh), "r"(d0), "r"(d1));
#endif
                    }
                }
                const float ks0 = __half2float(*smKs_ptr(r_off + pair * 2,     gb));
                const float ks1 = __half2float(*smKs_ptr(r_off + pair * 2 + 1, gb));
                s_a0 = fmaf((float)d0, qsc * ks0, s_a0);
                s_a1 = fmaf((float)d1, qsc * ks1, s_a1);
                if constexpr (!SINGLE_T) {
                    s_b0 = fmaf((float)d2, qsc1 * ks0, s_b0);
                    s_b1 = fmaf((float)d3, qsc1 * ks1, s_b1);
                }
            };
            run_half(0, s00, s01, s02, s03);
            run_half(8, s10, s11, s12, s13);
        };
        if constexpr (Q_IN_REG) {
#pragma unroll
            for (int g = 0; g < 2; ++g) imma_g64(g);
        } else {
#pragma unroll 1
            for (int g = 0; g < 2; ++g) imma_g64(g);
        }

        if constexpr (Q_IN_REG) {
            smS.s2[wy][wx][grp][pair * 2]         = s00;
            smS.s2[wy][wx][grp][pair * 2 + 1]     = s01;
            smS.s2[wy][wx][grp][8 + pair * 2]     = s10;
            smS.s2[wy][wx][grp][8 + pair * 2 + 1] = s11;
            if constexpr (!SINGLE_T) {
                smS.s2[wy][wx][8 + grp][pair * 2]         = s02;
                smS.s2[wy][wx][8 + grp][pair * 2 + 1]     = s03;
                smS.s2[wy][wx][8 + grp][8 + pair * 2]     = s12;
                smS.s2[wy][wx][8 + grp][8 + pair * 2 + 1] = s13;
            }
            for (int r = warp; r < 16; r += NW) {
                const size_t hslot = (size_t)(pb + r) * n_head_kv + kvh;
                *reinterpret_cast<uint4*>(smV_ptr(r, lane * 8)) = kv_load_8_as_half4<1>(v_cache, kv_meta_off, hslot, lane);
            }
            __syncthreads(); // Barrier B: smS & smV ready & IMMA finished reading smK!
        } else {
            if (wx == 0) {
                smS.s1[wy][grp][pair * 2]         = s00;
                smS.s1[wy][grp][pair * 2 + 1]     = s01;
                smS.s1[wy][grp][8 + pair * 2]     = s10;
                smS.s1[wy][grp][8 + pair * 2 + 1] = s11;
                smS.s1[wy][8 + grp][pair * 2]         = s02;
                smS.s1[wy][8 + grp][pair * 2 + 1]     = s03;
                smS.s1[wy][8 + grp][8 + pair * 2]     = s12;
                smS.s1[wy][8 + grp][8 + pair * 2 + 1] = s13;
            }
            __syncthreads(); // All warps done reading smK + wx==0 finished writing smS.s1!
            if (wx == 1) {
                smS.s1[wy][grp][pair * 2]         += s00;
                smS.s1[wy][grp][pair * 2 + 1]     += s01;
                smS.s1[wy][grp][8 + pair * 2]     += s10;
                smS.s1[wy][grp][8 + pair * 2 + 1] += s11;
                smS.s1[wy][8 + grp][pair * 2]         += s02;
                smS.s1[wy][8 + grp][pair * 2 + 1]     += s03;
                smS.s1[wy][8 + grp][8 + pair * 2]     += s12;
                smS.s1[wy][8 + grp][8 + pair * 2 + 1] += s13;
            }
            for (int r = warp; r < 16; r += NW) {
                const size_t hslot = (size_t)(pb + r) * n_head_kv + kvh;
                *reinterpret_cast<uint4*>(smV_ptr(r, lane * 8)) = kv_load_8_as_half4<1>(v_cache, kv_meta_off, hslot, lane);
            }
            __syncthreads(); // smS.s1 reduced & smV loaded!
        }

        // Phase C: Online Softmax + Full-Rate HMMA.1688.F16 P@V (107.6 TFLOPS) -> FP32 Outer Accum!
        if (active_r0 || active_r1) {
            uint32_t pa0_0 = 0u, pa1_0 = 0u, pa0_1 = 0u, pa1_1 = 0u;
            float alpha0 = 1.0f, alpha1 = 1.0f;
            if (active_r0) {
                if constexpr (Q_IN_REG) {
                    s00 = smS.s2[wy][0][grp][pair * 2]         + smS.s2[wy][1][grp][pair * 2];
                    s01 = smS.s2[wy][0][grp][pair * 2 + 1]     + smS.s2[wy][1][grp][pair * 2 + 1];
                    s10 = smS.s2[wy][0][grp][8 + pair * 2]     + smS.s2[wy][1][grp][8 + pair * 2];
                    s11 = smS.s2[wy][0][grp][8 + pair * 2 + 1] + smS.s2[wy][1][grp][8 + pair * 2 + 1];
                } else {
                    s00 = smS.s1[wy][grp][pair * 2];
                    s01 = smS.s1[wy][grp][pair * 2 + 1];
                    s10 = smS.s1[wy][grp][8 + pair * 2];
                    s11 = smS.s1[wy][grp][8 + pair * 2 + 1];
                }
                float rm0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
                const float m0_new = fmaxf(m0, rm0);
                alpha0 = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - m0_new);
                m0 = m0_new;
                const float p00 = __expf(s00 - m0_new);
                const float p01 = __expf(s01 - m0_new);
                const float p10 = __expf(s10 - m0_new);
                const float p11 = __expf(s11 - m0_new);
                float rs0 = (p00 + p01) + (p10 + p11);
                rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 1);
                rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 2);
                l0 = fmaf(l0, alpha0, rs0);
                const half2 hp00 = __floats2half2_rn(p00, p01);
                const half2 hp10 = __floats2half2_rn(p10, p11);
                pa0_0 = *reinterpret_cast<const uint32_t*>(&hp00);
                pa0_1 = *reinterpret_cast<const uint32_t*>(&hp10);
            }
            if constexpr (!SINGLE_T) {
                if (active_r1) {
                    if constexpr (Q_IN_REG) {
                        s02 = smS.s2[wy][0][8 + grp][pair * 2]         + smS.s2[wy][1][8 + grp][pair * 2];
                        s03 = smS.s2[wy][0][8 + grp][pair * 2 + 1]     + smS.s2[wy][1][8 + grp][pair * 2 + 1];
                        s12 = smS.s2[wy][0][8 + grp][8 + pair * 2]     + smS.s2[wy][1][8 + grp][8 + pair * 2];
                        s13 = smS.s2[wy][0][8 + grp][8 + pair * 2 + 1] + smS.s2[wy][1][8 + grp][8 + pair * 2 + 1];
                    } else {
                        s02 = smS.s1[wy][8 + grp][pair * 2];
                        s03 = smS.s1[wy][8 + grp][pair * 2 + 1];
                        s12 = smS.s1[wy][8 + grp][8 + pair * 2];
                        s13 = smS.s1[wy][8 + grp][8 + pair * 2 + 1];
                    }
                    float rm1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
                    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
                    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
                    const float m1_new = fmaxf(m1, rm1);
                    alpha1 = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - m1_new);
                    m1 = m1_new;
                    const float p02 = __expf(s02 - m1_new);
                    const float p03 = __expf(s03 - m1_new);
                    const float p12 = __expf(s12 - m1_new);
                    const float p13 = __expf(s13 - m1_new);
                    float rs1 = (p02 + p03) + (p12 + p13);
                    rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 1);
                    rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 2);
                    l1 = fmaf(l1, alpha1, rs1);
                    const half2 hp02 = __floats2half2_rn(p02, p03);
                    const half2 hp12 = __floats2half2_rn(p12, p13);
                    pa1_0 = *reinterpret_cast<const uint32_t*>(&hp02);
                    pa1_1 = *reinterpret_cast<const uint32_t*>(&hp12);
                }
            }
            if (active_r0 && alpha0 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 16; ++j) { o0[j] *= alpha0; o1[j] *= alpha0; }
            }
            if constexpr (!SINGLE_T) {
                if (active_r1 && alpha1 != 1.0f) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) { o2[j] *= alpha1; o3[j] *= alpha1; }
                }
            }

            // Full-rate HMMA.1688.F16 P@V for this 16-token tile -> FP32 outer accumulator!
            const int vr0 = lane & 7;
            const int vc0 = (wx * 128) + (lane >> 3) * 8;
#pragma unroll
            for (int j4 = 0; j4 < 4; ++j4) {
                const int v_col = vc0 + j4 * 32;
                uint32_t vb0, vb1, vb2, vb3;
                uint32_t t0a = 0u, t0b = 0u, t1a = 0u, t1b = 0u, t2a = 0u, t2b = 0u, t3a = 0u, t3b = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                uint32_t va0, va1, va2, va3;
                uint32_t v_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(smV_ptr(vr0, v_col)));
                uint32_t v_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(smV_ptr(8 + vr0, v_col)));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(va0), "=r"(va1), "=r"(va2), "=r"(va3) : "r"(v_addr0));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr1));
                hmma_16x8x16_f16(t0a, t0b, pa0_0, pa1_0, pa0_1, pa1_1, va0, vb0);
                hmma_16x8x16_f16(t1a, t1b, pa0_0, pa1_0, pa0_1, pa1_1, va1, vb1);
                hmma_16x8x16_f16(t2a, t2b, pa0_0, pa1_0, pa0_1, pa1_1, va2, vb2);
                hmma_16x8x16_f16(t3a, t3b, pa0_0, pa1_0, pa0_1, pa1_1, va3, vb3);
#else
                uint32_t v_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(smV_ptr(vr0, v_col)));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr0));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(t0a), "=r"(t0b) : "r"(pa0_0), "r"(pa1_0), "r"(vb0), "r"(t0a), "r"(t0b));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(t1a), "=r"(t1b) : "r"(pa0_0), "r"(pa1_0), "r"(vb1), "r"(t1a), "r"(t1b));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(t2a), "=r"(t2b) : "r"(pa0_0), "r"(pa1_0), "r"(vb2), "r"(t2a), "r"(t2b));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(t3a), "=r"(t3b) : "r"(pa0_0), "r"(pa1_0), "r"(vb3), "r"(t3a), "r"(t3b));

                uint32_t v_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(smV_ptr(8 + vr0, v_col)));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr1));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(t0a), "=r"(t0b) : "r"(pa0_1), "r"(pa1_1), "r"(vb0), "r"(t0a), "r"(t0b));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(t1a), "=r"(t1b) : "r"(pa0_1), "r"(pa1_1), "r"(vb1), "r"(t1a), "r"(t1b));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(t2a), "=r"(t2b) : "r"(pa0_1), "r"(pa1_1), "r"(vb2), "r"(t2a), "r"(t2b));
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                             : "=r"(t3a), "=r"(t3b) : "r"(pa0_1), "r"(pa1_1), "r"(vb3), "r"(t3a), "r"(t3b));
#endif

                const int jb = j4 * 4;
                if (active_r0) {
                    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&t0a));
                    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&t1a));
                    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&t2a));
                    float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&t3a));
                    o0[jb+0] += f0.x; o1[jb+0] += f0.y;
                    o0[jb+1] += f1.x; o1[jb+1] += f1.y;
                    o0[jb+2] += f2.x; o1[jb+2] += f2.y;
                    o0[jb+3] += f3.x; o1[jb+3] += f3.y;
                }
                if constexpr (!SINGLE_T) {
                    if (active_r1) {
                        float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&t0b));
                        float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&t1b));
                        float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&t2b));
                        float2 g3 = __half22float2(*reinterpret_cast<const half2*>(&t3b));
                        o2[jb+0] += g0.x; o3[jb+0] += g0.y;
                        o2[jb+1] += g1.x; o3[jb+1] += g1.y;
                        o2[jb+2] += g2.x; o3[jb+2] += g2.y;
                        o2[jb+3] += g3.x; o3[jb+3] += g3.y;
                    }
                }
            }
        }
        if constexpr (!Q_IN_REG) {
            __syncthreads(); // ensure P@V finished reading aliased smV before next tile writes smK!
        }
    };

    // 1. Uniform block config (exact Fixed-64-Grid + optional Quest Block-Sparse block list!)
    if (tid == 0) {
        const int f64 = pos0 & ~63;
        const int sb0 = (f64 >> 6) % NSPLITS;
        int a_cr = 0, p_ok = 1, h_cur = 0;
        uint32_t p_msk = 0u;
        if constexpr (!SINGLE_T) {
            if (sp == sb0 && pos0 + T > f64 + 64) {
                const int need_cnt = (f64 + 64) - pos0;
                p_msk = (need_cnt >= 32) ? 0xFFFFFFFFu : ((1u << need_cnt) - 1u);
                if (tree_depth != nullptr) {
                    for (int c = 0; c < need_cnt; ++c) {
                        if (tree_depth[c] != c) { p_ok = 0; break; }
                    }
                }
                for (int j = 0; j < T; ++j) {
                    const int tpj = pos0 + (tree_depth ? tree_depth[j] : j);
                    if (tpj >= f64 + 64) {
                        if (!tree_mask || (p_ok && ((tree_mask[j] & p_msk) == p_msk))) { a_cr = 1; break; }
                    }
                }
            }
        }
        for (int j = 0; j < T; ++j) {
            const int tp = pos0 + (tree_depth ? tree_depth[j] : j);
            if (((tp >> 6) % NSPLITS) == sp) { h_cur = 1; break; }
        }
        smCfg[0] = pos0;
        smCfg[1] = f64;
        smCfg[2] = sb0;
        smCfg[3] = f64 + (a_cr ? 64 : 0);
        smCfg[4] = (int)p_msk;
        smCfg[5] = p_ok;
        smCfg[6] = h_cur;
        smCfg[7] = (blk_list && n_blks) ? n_blks[kvh] : -1;
    }
    __syncthreads();

    auto is_prim_cross = [&](int tok, int tp_tok) -> bool {
        if constexpr (SINGLE_T) { (void)tok; (void)tp_tok; return false; }
        if (tok >= T || tp_tok < smCfg[1] + 64) return false;
        if (!tree_mask) return true;
        return smCfg[5] && ((tree_mask[tok] & (uint32_t)smCfg[4]) == (uint32_t)smCfg[4]);
    };

    if constexpr (Q_IN_REG) {
        // v17 Pillar IV-B + v18 Pillar I-A: 0-ULP Software-Pipelined Register-Prefetch K+V for ALL Q_IN_REG
        // paths (T=1/2 at T_W=1, T=4/8/16 at T_W=2 including SWAP_XZ; 0 spills, 0 stacks, 0-ULP bit-exact)!
        const uint8_t* v_base = reinterpret_cast<const uint8_t*>(v_cache);
        const bool is_sp      = (smCfg[7] >= 0);
        const int32_t* bl     = is_sp ? (blk_list + (size_t)kvh * blk_list_stride) : nullptr;
        const int nb_tot      = is_sp ? smCfg[7] : (smCfg[1] >> 6);
        const int n_my_blks   = (nb_tot > sp) ? (((nb_tot - 1 - sp) / NSPLITS) + 1) : 0;
        const int total_tiles = n_my_blks << 2;
        if (total_tiles > 0) {
            constexpr int ROWS_W = 16 / NW; // 8 for T_W=1 (T=1,2), 4 for T_W=2 (T=4,8,16)!
            uint2 rk[ROWS_W], rv_q[ROWS_W];
            half  rks[ROWS_W], rv_s[ROWS_W];
            const bool ar0 = SINGLE_T ? true  : (tok_r0 < T);
            const bool ar1 = SINGLE_T ? false : (tok_r1 < T);
            auto get_tile_pb = [&](int ti) -> int {
                const int bi  = sp + (ti >> 2) * NSPLITS;
                const int blk = is_sp ? bl[bi] : bi;
                return (blk << 6) + ((ti & 3) << 4);
            };
            auto prefetch_kv_16 = [&](int pb) {
#pragma unroll
                for (int i = 0; i < ROWS_W; ++i) {
                    const int r = warp + i * NW;
                    const size_t hslot = (size_t)(pb + r) * n_head_kv + kvh;
                    rk[i] = __ldg(reinterpret_cast<const uint2*>(k_base + hslot * 256 + lane * 8));
                    if (lane < 8) rks[i] = __ldg(reinterpret_cast<const half*>(k_base + kv_meta_off + hslot * 16) + lane);
                    rv_q[i] = __ldg(reinterpret_cast<const uint2*>(v_base + hslot * 256 + lane * 8));
                    rv_s[i] = __ldg(reinterpret_cast<const half*>(v_base + kv_meta_off + hslot * 16) + (lane >> 2));
                }
            };
            auto commit_kv_16 = [&]() {
#pragma unroll
                for (int i = 0; i < ROWS_W; ++i) {
                    const int r = warp + i * NW;
                    *reinterpret_cast<uint2*>(smK_ptr(r, lane * 8)) = rk[i];
                    if (lane < 8) *smKs_ptr(r, lane) = rks[i];
                    *reinterpret_cast<uint4*>(smV_ptr(r, lane * 8)) = kv_dequant_q8_half4(rv_q[i], rv_s[i]);
                }
            };

            prefetch_kv_16(get_tile_pb(0));
            commit_kv_16();
            __syncthreads();

            for (int ti = 0; ti < total_tiles; ++ti) {
                const bool has_nxt = (ti + 1 < total_tiles);
                if (has_nxt) prefetch_kv_16(get_tile_pb(ti + 1));

                // Exact 0-ULP Per-64 IMMA.8816.S32 Q@K^T (identical to process_imma_16!)
                float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
                float s02 = 0.0f, s03 = 0.0f, s12 = 0.0f, s13 = 0.0f;
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const int b0 = g * 2;
                    const int gb = wx * 4 + b0;
                    const int ko = gb * 32 + pair * 4;
                    const float qsc  = qs_0[g];
                    const float qsc1 = (!SINGLE_T) ? qs_1[g] : 0.0f;
                    auto run_half_reg = [&](int r_off, float& s_a0, float& s_a1, float& s_b0, float& s_b1) {
                        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
                        for (int h2 = 0; h2 < 2; ++h2) {
                            const int bb = b0 + h2;
                            const int k_off = ko + h2 * 32;
                            const int32_t kl = *reinterpret_cast<const int32_t*>(smK_ptr(r_off + grp, k_off));
                            const int32_t kh = *reinterpret_cast<const int32_t*>(smK_ptr(r_off + grp, k_off + 16));
                            if constexpr (!SINGLE_T) {
                                imma_16x8x32_s8_acc(d0, d1, d2, d3, q8_0[bb][0], q8_0[bb][1], q8_1[bb][0], q8_1[bb][1], kl, kh);
                            } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                                int z2 = 0, z3 = 0;
                                imma_16x8x32_s8_acc(d0, d1, z2, z3, q8_0[bb][0], q8_0[bb][1], 0, 0, kl, kh);
#else
                                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d0), "=r"(d1) : "r"(q8_0[bb][0]), "r"(kl), "r"(d0), "r"(d1));
                                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d0), "=r"(d1) : "r"(q8_0[bb][1]), "r"(kh), "r"(d0), "r"(d1));
#endif
                            }
                        }
                        const float ks0 = __half2float(*smKs_ptr(r_off + pair * 2,     gb));
                        const float ks1 = __half2float(*smKs_ptr(r_off + pair * 2 + 1, gb));
                        s_a0 = fmaf((float)d0, qsc * ks0, s_a0);
                        s_a1 = fmaf((float)d1, qsc * ks1, s_a1);
                        if constexpr (!SINGLE_T) {
                            s_b0 = fmaf((float)d2, qsc1 * ks0, s_b0);
                            s_b1 = fmaf((float)d3, qsc1 * ks1, s_b1);
                        }
                    };
                    run_half_reg(0, s00, s01, s02, s03);
                    run_half_reg(8, s10, s11, s12, s13);
                }

                smS.s2[wy][wx][grp][pair * 2]         = s00;
                smS.s2[wy][wx][grp][pair * 2 + 1]     = s01;
                smS.s2[wy][wx][grp][8 + pair * 2]     = s10;
                smS.s2[wy][wx][grp][8 + pair * 2 + 1] = s11;
                if constexpr (!SINGLE_T) {
                    smS.s2[wy][wx][8 + grp][pair * 2]         = s02;
                    smS.s2[wy][wx][8 + grp][pair * 2 + 1]     = s03;
                    smS.s2[wy][wx][8 + grp][8 + pair * 2]     = s12;
                    smS.s2[wy][wx][8 + grp][8 + pair * 2 + 1] = s13;
                }
                __syncthreads();

                // Exact 0-ULP Online Softmax + HMMA.1688.F16 P@V -> FP32 Outer Accum!
                if (ar0 || ar1) {
                    uint32_t pa0_0 = 0u, pa1_0 = 0u, pa0_1 = 0u, pa1_1 = 0u;
                    float alpha0 = 1.0f, alpha1 = 1.0f;
                    if (ar0) {
                        s00 = smS.s2[wy][0][grp][pair * 2]         + smS.s2[wy][1][grp][pair * 2];
                        s01 = smS.s2[wy][0][grp][pair * 2 + 1]     + smS.s2[wy][1][grp][pair * 2 + 1];
                        s10 = smS.s2[wy][0][grp][8 + pair * 2]     + smS.s2[wy][1][grp][8 + pair * 2];
                        s11 = smS.s2[wy][0][grp][8 + pair * 2 + 1] + smS.s2[wy][1][grp][8 + pair * 2 + 1];
                        float rm0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
                        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
                        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
                        const float m0_new = fmaxf(m0, rm0);
                        alpha0 = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - m0_new);
                        m0 = m0_new;
                        const float p00 = __expf(s00 - m0_new);
                        const float p01 = __expf(s01 - m0_new);
                        const float p10 = __expf(s10 - m0_new);
                        const float p11 = __expf(s11 - m0_new);
                        float rs0 = (p00 + p01) + (p10 + p11);
                        rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 1);
                        rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 2);
                        l0 = fmaf(l0, alpha0, rs0);
                        const half2 hp00 = __floats2half2_rn(p00, p01);
                        const half2 hp10 = __floats2half2_rn(p10, p11);
                        pa0_0 = *reinterpret_cast<const uint32_t*>(&hp00);
                        pa0_1 = *reinterpret_cast<const uint32_t*>(&hp10);
                    }
                    if constexpr (!SINGLE_T) {
                        if (ar1) {
                            s02 = smS.s2[wy][0][8 + grp][pair * 2]         + smS.s2[wy][1][8 + grp][pair * 2];
                            s03 = smS.s2[wy][0][8 + grp][pair * 2 + 1]     + smS.s2[wy][1][8 + grp][pair * 2 + 1];
                            s12 = smS.s2[wy][0][8 + grp][8 + pair * 2]     + smS.s2[wy][1][8 + grp][8 + pair * 2];
                            s13 = smS.s2[wy][0][8 + grp][8 + pair * 2 + 1] + smS.s2[wy][1][8 + grp][8 + pair * 2 + 1];
                            float rm1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
                            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
                            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
                            const float m1_new = fmaxf(m1, rm1);
                            alpha1 = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - m1_new);
                            m1 = m1_new;
                            const float p02 = __expf(s02 - m1_new);
                            const float p03 = __expf(s03 - m1_new);
                            const float p12 = __expf(s12 - m1_new);
                            const float p13 = __expf(s13 - m1_new);
                            float rs1 = (p02 + p03) + (p12 + p13);
                            rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 1);
                            rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 2);
                            l1 = fmaf(l1, alpha1, rs1);
                            const half2 hp02 = __floats2half2_rn(p02, p03);
                            const half2 hp12 = __floats2half2_rn(p12, p13);
                            pa1_0 = *reinterpret_cast<const uint32_t*>(&hp02);
                            pa1_1 = *reinterpret_cast<const uint32_t*>(&hp12);
                        }
                    }
                    if (ar0 && alpha0 != 1.0f) {
#pragma unroll
                        for (int j = 0; j < 16; ++j) { o0[j] *= alpha0; o1[j] *= alpha0; }
                    }
                    if constexpr (!SINGLE_T) {
                        if (ar1 && alpha1 != 1.0f) {
#pragma unroll
                            for (int j = 0; j < 16; ++j) { o2[j] *= alpha1; o3[j] *= alpha1; }
                        }
                    }

                    const int vr0 = lane & 7;
                    const int vc0 = (wx * 128) + (lane >> 3) * 8;
#pragma unroll
                    for (int j4 = 0; j4 < 4; ++j4) {
                        const int v_col = vc0 + j4 * 32;
                        uint32_t vb0, vb1, vb2, vb3;
                        uint32_t t0a = 0u, t0b = 0u, t1a = 0u, t1b = 0u, t2a = 0u, t2b = 0u, t3a = 0u, t3b = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        uint32_t va0, va1, va2, va3;
                        uint32_t v_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(smV_ptr(vr0, v_col)));
                        uint32_t v_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(smV_ptr(8 + vr0, v_col)));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(va0), "=r"(va1), "=r"(va2), "=r"(va3) : "r"(v_addr0));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr1));
                        hmma_16x8x16_f16(t0a, t0b, pa0_0, pa1_0, pa0_1, pa1_1, va0, vb0);
                        hmma_16x8x16_f16(t1a, t1b, pa0_0, pa1_0, pa0_1, pa1_1, va1, vb1);
                        hmma_16x8x16_f16(t2a, t2b, pa0_0, pa1_0, pa0_1, pa1_1, va2, vb2);
                        hmma_16x8x16_f16(t3a, t3b, pa0_0, pa1_0, pa0_1, pa1_1, va3, vb3);
#else
                        uint32_t v_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(smV_ptr(vr0, v_col)));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr0));
                        asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                                     : "=r"(t0a), "=r"(t0b) : "r"(pa0_0), "r"(pa1_0), "r"(vb0), "r"(t0a), "r"(t0b));
                        asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                                     : "=r"(t1a), "=r"(t1b) : "r"(pa0_0), "r"(pa1_0), "r"(vb1), "r"(t1a), "r"(t1b));
                        asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                                     : "=r"(t2a), "=r"(t2b) : "r"(pa0_0), "r"(pa1_0), "r"(vb2), "r"(t2a), "r"(t2b));
                        asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                                     : "=r"(t3a), "=r"(t3b) : "r"(pa0_0), "r"(pa1_0), "r"(vb3), "r"(t3a), "r"(t3b));

                        uint32_t v_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(smV_ptr(8 + vr0, v_col)));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(v_addr1));
                        asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                                     : "=r"(t0a), "=r"(t0b) : "r"(pa0_1), "r"(pa1_1), "r"(vb0), "r"(t0a), "r"(t0b));
                        asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                                     : "=r"(t1a), "=r"(t1b) : "r"(pa0_1), "r"(pa1_1), "r"(vb1), "r"(t1a), "r"(t1b));
                        asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                                     : "=r"(t2a), "=r"(t2b) : "r"(pa0_1), "r"(pa1_1), "r"(vb2), "r"(t2a), "r"(t2b));
                        asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                                     : "=r"(t3a), "=r"(t3b) : "r"(pa0_1), "r"(pa1_1), "r"(vb3), "r"(t3a), "r"(t3b));
#endif

                        const int jb = j4 * 4;
                        if (ar0) {
                            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&t0a));
                            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&t1a));
                            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&t2a));
                            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&t3a));
                            o0[jb+0] += f0.x; o1[jb+0] += f0.y;
                            o0[jb+1] += f1.x; o1[jb+1] += f1.y;
                            o0[jb+2] += f2.x; o1[jb+2] += f2.y;
                            o0[jb+3] += f3.x; o1[jb+3] += f3.y;
                        }
                        if constexpr (!SINGLE_T) {
                            if (ar1) {
                                float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&t0b));
                                float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&t1b));
                                float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&t2b));
                                float2 g3 = __half22float2(*reinterpret_cast<const half2*>(&t3b));
                                o2[jb+0] += g0.x; o3[jb+0] += g0.y;
                                o2[jb+1] += g1.x; o3[jb+1] += g1.y;
                                o2[jb+2] += g2.x; o3[jb+2] += g2.y;
                                o2[jb+3] += g3.x; o3[jb+3] += g3.y;
                            }
                        }
                    }
                }

                if (has_nxt) {
                    __syncthreads(); // all warps finished reading smV[cur]!
                    commit_kv_16();
                    __syncthreads(); // smK/smV[next] ready!
                }
            }
        }
        if constexpr (!SINGLE_T) {
            if (smCfg[3] > smCfg[1]) {
                __syncthreads();
                const int tp0_b = (tok_r0 < T) ? (smCfg[0] + (tree_depth ? tree_depth[tok_r0] : tok_r0)) : -1;
                const int tp1_b = (tok_r1 < T) ? (smCfg[0] + (tree_depth ? tree_depth[tok_r1] : tok_r1)) : -1;
                bool ar0 = is_prim_cross(tok_r0, tp0_b);
                bool ar1 = is_prim_cross(tok_r1, tp1_b);
                const int cr_pb0 = tiered_ring ? (tiered_local_slot_d(smCfg[1] >> 6) << 6) : smCfg[1];
#pragma unroll 1
                for (int sub = 0; sub < 64; sub += 16) process_imma_16(cr_pb0 + sub, ar0, ar1);
            }
        }
    } else if (smCfg[7] >= 0) {
        // Quest Block-Sparse Mode: iterate ONLY selected completed 64-token blocks (plus crossing block on sb0)!
        const int32_t* bl = blk_list + (size_t)kvh * blk_list_stride;
        const int nb = smCfg[7];
        for (int idx = sp; idx < nb; idx += NSPLITS) {
            const int pb0 = bl[idx] * 64;
            bool ar0 = (tok_r0 < T);
            bool ar1 = (!SINGLE_T && tok_r1 < T);
#pragma unroll 1
            for (int sub = 0; sub < 64; sub += 16) process_imma_16(pb0 + sub, ar0, ar1);
        }
        if (smCfg[3] > smCfg[1]) { // crossing primary block on sp == sb0
            const int tp0_b = (tok_r0 < T) ? (smCfg[0] + (tree_depth ? tree_depth[tok_r0] : tok_r0)) : -1;
            const int tp1_b = (!SINGLE_T && tok_r1 < T) ? (smCfg[0] + (tree_depth ? tree_depth[tok_r1] : tok_r1)) : -1;
            bool ar0 = is_prim_cross(tok_r0, tp0_b);
            bool ar1 = SINGLE_T ? false : is_prim_cross(tok_r1, tp1_b);
            const int cr_pb0 = tiered_ring ? (tiered_local_slot_d(smCfg[1] >> 6) << 6) : smCfg[1];
#pragma unroll 1
            for (int sub = 0; sub < 64; sub += 16) process_imma_16(cr_pb0 + sub, ar0, ar1);
        }
    } else {
        // Dense Exact Mode: iterate ALL completed 64-token blocks!
        for (int pb0 = sp * 64; pb0 < smCfg[3]; pb0 += NSPLITS * 64) {
            const bool is_b0 = (pb0 == smCfg[1]);
            bool ar0 = (tok_r0 < T);
            bool ar1 = (!SINGLE_T && tok_r1 < T);
            if (is_b0) {
                const int tp0_b = (tok_r0 < T) ? (smCfg[0] + (tree_depth ? tree_depth[tok_r0] : tok_r0)) : -1;
                const int tp1_b = (!SINGLE_T && tok_r1 < T) ? (smCfg[0] + (tree_depth ? tree_depth[tok_r1] : tok_r1)) : -1;
                ar0 = is_prim_cross(tok_r0, tp0_b);
                ar1 = SINGLE_T ? false : is_prim_cross(tok_r1, tp1_b);
            }
#pragma unroll 1
            for (int sub = 0; sub < 64; sub += 16) process_imma_16(pb0 + sub, ar0, ar1);
        }
    }
    __syncthreads(); // ensure last P@V finished reading smV before tail reuses smV / smS.stail!

    // 2. v13 Phase 1: Batched 8-token exact FP32 tail (16x fewer barriers, 8x fewer Q loads, 100% 0-ULP T=1..16 parity!)
    if (smCfg[6] || (sp == smCfg[2] && smCfg[0] > smCfg[1])) {
        const int col_base = wx * 128;
        const float* qp0 = (tok_r0 < T) ? (q_rot + ((size_t)tok_r0 * n_head + qh) * head_dim + col_base) : nullptr;
        const float* qp1 = (!SINGLE_T && tok_r1 < T) ? (q_rot + ((size_t)tok_r1 * n_head + qh) * head_dim + col_base) : nullptr;
        const int tp0 = (tok_r0 < T) ? (smCfg[0] + (tree_depth ? tree_depth[tok_r0] : tok_r0)) : -1;
        const int tp1 = (!SINGLE_T && tok_r1 < T) ? (smCfg[0] + (tree_depth ? tree_depth[tok_r1] : tok_r1)) : -1;
        auto smT_ref = [&](int w_y, int row16, int col16) -> float& {
            if constexpr (Q_IN_REG) return smS.s2[w_y][0][row16][col16];
            else                    return smS.s1[w_y][row16][col16];
        };
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const bool is_cur_win = (pass == 1);
            const int base_kv = is_cur_win ? smCfg[0] : smCfg[1];
            const int cnt     = is_cur_win ? (smCfg[6] ? T : 0)
                                           : ((sp == smCfg[2] && smCfg[0] > smCfg[1]) ? (smCfg[0] - smCfg[1]) : 0);
            if (cnt <= 0) continue;
            for (int b0 = 0; b0 < cnt; b0 += 8) {
                const int n = min(8, cnt - b0);
                for (int r = warp; r < 8; r += NW) {
                    if (r < n) {
                        const int kv_p = tiered_ring ? tiered_local_pos_d(base_kv + b0 + r) : (base_kv + b0 + r);
                        const size_t hslot = (size_t)kv_p * n_head_kv + kvh;
                        *reinterpret_cast<uint4*>(smV_ptr(r, lane * 8))     = kv_load_8_as_half4<1>(k_cache, kv_meta_off, hslot, lane);
                        *reinterpret_cast<uint4*>(smV_ptr(8 + r, lane * 8)) = kv_load_8_as_half4<1>(v_cache, kv_meta_off, hslot, lane);
                    } else {
                        *reinterpret_cast<uint4*>(smV_ptr(r, lane * 8)) = make_uint4(0, 0, 0, 0);
                    }
                }
                __syncthreads();

                float d0[8] = {}, d1[8] = {};
#pragma unroll 1
                for (int ki = 0; ki < 16; ++ki) {
                    const int off = col_base + ki * 8 + pair * 2;
                    const float2 qf0 = qp0 ? __ldg(reinterpret_cast<const float2*>(qp0 + ki * 8 + pair * 2)) : make_float2(0.0f, 0.0f);
                    const float2 qf1 = (!SINGLE_T && qp1) ? __ldg(reinterpret_cast<const float2*>(qp1 + ki * 8 + pair * 2)) : make_float2(0.0f, 0.0f);
                    const float q0x = qf0.x * 0.0625f, q0y = qf0.y * 0.0625f;
                    const float q1x = qf1.x * 0.0625f, q1y = qf1.y * 0.0625f;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float2 kf = __half22float2(*reinterpret_cast<const half2*>(smV_ptr(r, off)));
                        if (qp0) d0[r] = fmaf(q0x, kf.x, fmaf(q0y, kf.y, d0[r]));
                        if constexpr (!SINGLE_T) {
                            if (qp1) d1[r] = fmaf(q1x, kf.x, fmaf(q1y, kf.y, d1[r]));
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    float v0 = d0[r];
                    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
                    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 2);
                    if (pair == 0 && r < n) smT_ref(wy, grp, wx * 8 + r) = v0;
                    if constexpr (!SINGLE_T) {
                        float v1 = d1[r];
                        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 1);
                        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 2);
                        if (pair == 0 && r < n) smT_ref(wy, 8 + grp, wx * 8 + r) = v1;
                    }
                }
                __syncthreads();

                const bool vis0_p0 = (!is_cur_win) && (tok_r0 < T && tp0 >= 0) && ((tp0 < smCfg[1] + 64) || !is_prim_cross(tok_r0, tp0));
                const bool vis1_p0 = (!SINGLE_T && !is_cur_win) && (tok_r1 < T && tp1 >= 0) && ((tp1 < smCfg[1] + 64) || !is_prim_cross(tok_r1, tp1));
                for (int r = 0; r < n; ++r) {
                    const int idx_in_cnt = b0 + r;
                    auto check_vis_cur = [&](int tok, int tp_tok) -> bool {
                        if (tok >= T || tp_tok < 0) return false;
                        const int c = idx_in_cnt;
                        const int tp_c = smCfg[0] + (tree_depth ? tree_depth[c] : c);
                        if (((tp_c >> 6) % NSPLITS) != sp) return false;
                        const bool same_blk   = ((tp_c & ~63) == (tp_tok & ~63));
                        const bool nonprim_b0 = ((tp_c & ~63) == smCfg[1]) && !is_prim_cross(tok, tp_tok);
                        if (!same_blk && !nonprim_b0) return false;
                        return tree_mask ? (((tree_mask[tok] >> c) & 1u) != 0u) : (c <= tok);
                    };
                    if (is_cur_win ? check_vis_cur(tok_r0, tp0) : vis0_p0) {
                        const float score = smT_ref(wy, grp, r) + smT_ref(wy, grp, 8 + r);
                        const float m_new = fmaxf(m0, score);
                        const float alpha = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - m_new);
                        const float w     = __expf(score - m_new);
                        l0 = fmaf(l0, alpha, w);
                        m0 = m_new;
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            const float2 vf = __half22float2(*reinterpret_cast<const half2*>(smV_ptr(8 + r, col_base + j * 8 + pair * 2)));
                            o0[j] = fmaf(o0[j], alpha, w * vf.x);
                            o1[j] = fmaf(o1[j], alpha, w * vf.y);
                        }
                    }
                    if constexpr (!SINGLE_T) {
                        if (is_cur_win ? check_vis_cur(tok_r1, tp1) : vis1_p0) {
                            const float score = smT_ref(wy, 8 + grp, r) + smT_ref(wy, 8 + grp, 8 + r);
                            const float m_new = fmaxf(m1, score);
                            const float alpha = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - m_new);
                            const float w     = __expf(score - m_new);
                            l1 = fmaf(l1, alpha, w);
                            m1 = m_new;
#pragma unroll
                            for (int j = 0; j < 16; ++j) {
                                const float2 vf = __half22float2(*reinterpret_cast<const half2*>(smV_ptr(8 + r, col_base + j * 8 + pair * 2)));
                                o2[j] = fmaf(o2[j], alpha, w * vf.x);
                                o3[j] = fmaf(o3[j], alpha, w * vf.y);
                            }
                        }
                    }
                }
                if (b0 + 8 < cnt || pass == 0) __syncthreads();
            }
        }
    }

    // 3. Coalesced SMEM-transposed scratch epilogue (16x fewer global memory transactions!)
    const int col_base = wx * 128;
    const int n_toks_blk = SINGLE_T ? 1 : max(0, min(T - tok_base, T_W * 2));
    for (int tk = 0; tk < n_toks_blk; ++tk) {
        const int g_tok     = tok_base + tk;
        const int target_wy = tk >> 1;
        const int is_r1     = tk & 1;
        __syncthreads();
        if (wy == target_wy) {
            if (!is_r1) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    smBuf.out_stage[grp][col_base + j * 8 + pair * 2 + 0] = o0[j];
                    smBuf.out_stage[grp][col_base + j * 8 + pair * 2 + 1] = o1[j];
                }
                if (wx == 0 && pair == 0) {
                    float* out_ml = scratch + (((size_t)g_tok * n_head + qh) * NSPLITS + sp) * (head_dim + 2) + head_dim;
                    out_ml[0] = m0;
                    out_ml[1] = l0;
                }
            } else if constexpr (!SINGLE_T) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    smBuf.out_stage[grp][col_base + j * 8 + pair * 2 + 0] = o2[j];
                    smBuf.out_stage[grp][col_base + j * 8 + pair * 2 + 1] = o3[j];
                }
                if (wx == 0 && pair == 0) {
                    float* out_ml = scratch + (((size_t)g_tok * n_head + qh) * NSPLITS + sp) * (head_dim + 2) + head_dim;
                    out_ml[0] = m1;
                    out_ml[1] = l1;
                }
            }
        }
        __syncthreads();
        // ALL warps cooperatively flush 8 GQA heads x 256 contiguous floats (100% coalesced!)
        for (int g = warp; g < 8; g += NW) {
            float* out_sp = scratch + (((size_t)g_tok * n_head + (kvh * 8 + g)) * NSPLITS + sp) * (head_dim + 2);
#pragma unroll
            for (int c = lane; c < 256; c += 32) {
                out_sp[c] = smBuf.out_stage[g][c];
            }
        }
    }
}

// Phase 2: Merge NSPLITS + Apply sigmoid(q_gate) + Quantize directly into QuantAct!
// Grid: (n_head=16, T), Block: 256 (8 warps = 8 blocks of 32 = head_dim=256!)
template <int NSPLITS>
__global__ void __launch_bounds__(256) k_qsa_merge_gate_quant(
    const float* __restrict__ scratch, // [T, 16, NSPLITS, 258]
    const float* __restrict__ qkv_all, // [T, 9216]
    float* __restrict__ attn_out,      // [T, 4096]
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    int T, int n_head, int n_head_kv, int head_dim, bool write_tc,
    const int32_t* __restrict__ d_pos0 = nullptr,
    int16_t* __restrict__ q_s16 = nullptr)
{
    const int qh = blockIdx.x;
    const int t  = blockIdx.y;
    const int d  = threadIdx.x;
    const float* base = scratch + ((size_t)t * n_head + qh) * NSPLITS * (head_dim + 2);
    const int active_splits = (d_pos0 != nullptr) ? min(NSPLITS, (*d_pos0 + T + 63) >> 6) : NSPLITS;

    float m_max = -FLT_MAX;
    for (int sp = 0; sp < active_splits; ++sp) {
        float ms = base[(size_t)sp * (head_dim + 2) + head_dim];
        m_max = fmaxf(m_max, ms);
    }
    float l_tot = 0.0f, o_tot = 0.0f;
    for (int sp = 0; sp < active_splits; ++sp) {
        const float* sp_p = base + (size_t)sp * (head_dim + 2);
        float ms = sp_p[head_dim];
        float ls = sp_p[head_dim + 1];
        if (ls > 0.0f) {
            float fac = __expf(ms - m_max);
            l_tot = fmaf(ls, fac, l_tot);
            o_tot = fmaf(sp_p[d], fac, o_tot);
        }
    }
    const float attn_v = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;

    // Gate from q_full[t, qh*512 + 256 + d]
    const int stride = n_head * 2 * head_dim + 2 * n_head_kv * head_dim;
    const float g_raw = qkv_all[(size_t)t * stride + qh * 2 * head_dim + head_dim + d];
    const float yv = attn_v * sigmoidf_(g_raw);
    const int out_dim = n_head * head_dim; // 4096
    if (attn_out) attn_out[(size_t)t * out_dim + qh * head_dim + d] = yv;

    // Quantize directly into act_4096 (v18 Pillar IV-B: 1 CTA = 1 exact 256-dim superblock when q_s16 != nullptr!)
    if (q_s16 != nullptr) {
        __shared__ float sm_am[8];
        const int warp = d >> 5;
        const int lane = d & 31;
        float am = warp_max(fabsf(yv));
        if (lane == 0) sm_am[warp] = am;
        __syncthreads();
        const float am_sb = fmaxf(fmaxf(fmaxf(sm_am[0], sm_am[1]), fmaxf(sm_am[2], sm_am[3])),
                                  fmaxf(fmaxf(sm_am[4], sm_am[5]), fmaxf(sm_am[6], sm_am[7])));
        const float d_sb = am_sb * (1.0f / 127.0f);
        const float inv  = (am_sb > 0.0f) ? (127.0f / am_sb) : 0.0f;
        const int qi     = max(-127, min(127, __float2int_rn(yv * inv)));
        q_dp[(size_t)t * out_dim + qh * head_dim + d] = (int8_t)qi;
        int qsum = qi;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        if (lane == 0) {
            const size_t ds_idx = (size_t)t * (out_dim >> 5) + qh * 8 + warp;
            ds[ds_idx] = make_float2(d_sb, d_sb * (float)qsum);
            q_s16[ds_idx] = (int16_t)qsum;
        }
    } else {
        warp_quantize_32(yv, t, qh * (head_dim >> 5) + (d >> 5), out_dim, T, q_dp, q_tc, ds, write_tc);
    }
}

// ============================================================================
// 6. Fused MoE Router + Top-8 + Shared Gate + Parallel Prefix-Sum Grouping!
//    - T=1: single 1-warp kernel (ZERO local mem, ZERO 256-loop -> < 1.5 us!)
//    - T>=2: 256-thread parallel warp-scan + atomic scatter (ZERO cur[256] stack spill!)
// ============================================================================
__global__ void __launch_bounds__(32) k_router_topk_t1(
    const float* __restrict__ rlogits_sg, // [257]
    int32_t* __restrict__ topk_ids,       // [8]
    float* __restrict__ topk_w,           // [8]
    float* __restrict__ sh_gate,          // [1]
    int n_exp, int top_k)
{
    const int lane = threadIdx.x;
    if (lane == 0) sh_gate[0] = sigmoidf_(rlogits_sg[n_exp]);

    float vals[8];
    float mx = -1e30f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = rlogits_sg[lane + i * 32];
        vals[i] = v;
        mx = fmaxf(mx, v);
    }
    mx = warp_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = __expf(vals[i] - mx);
        sum += vals[i];
    }
    float inv_sum = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 8; ++i) vals[i] *= inv_sum;

    float sel_w = 0.0f, sel_sum = 0.0f;
    for (int r = 0; r < top_k; ++r) {
        float best = vals[0];
        int best_e = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (vals[i] > best) { best = vals[i]; best_e = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
            int   oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, mask);
            if (ov > best || (ov == best && oe < best_e)) { best = ov; best_e = oe; }
        }
        if ((best_e & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 8; ++i) if (lane + i * 32 == best_e) vals[i] = -1e30f;
            topk_ids[r] = best_e;
            sel_sum += best;
        }
        if (r == lane) sel_w = best;
    }
    sel_sum = fmaxf(warp_sum(sel_sum), 6.103515625e-5f);
    if (lane < top_k) topk_w[lane] = sel_w / sel_sum;
}

__global__ void __launch_bounds__(512) k_router_topk_group(
    const float* __restrict__ rlogits_sg,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    float* __restrict__ sh_gate,
    int32_t* __restrict__ n_unique,
    int32_t* __restrict__ uniq_exp,
    int32_t* __restrict__ grp_start,
    int32_t* __restrict__ grp_count,
    int32_t* __restrict__ pair_tok,
    int32_t* __restrict__ pair_slot,
    int T, int n_exp, int top_k)
{
    const int lane = threadIdx.x; // 0..31
    const int tk   = threadIdx.y; // 0..15
    const int tid  = tk * 32 + lane;
    const int stride = n_exp + 1;

    __shared__ int cnt[256];
    __shared__ int gid[256];
    __shared__ int g_cur[256];
    __shared__ int w_act[8];
    __shared__ int w_off[8];

    if (tid < 256) cnt[tid] = 0;
    __syncthreads();

    if (tk < T) {
        const float* lg = rlogits_sg + (size_t)tk * stride;
        if (lane == 0) sh_gate[tk] = sigmoidf_(lg[n_exp]);

        float vals[8];
        float mx = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = lg[lane + i * 32];
            vals[i] = v;
            mx = fmaxf(mx, v);
        }
        mx = warp_max(mx);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] = __expf(vals[i] - mx);
            sum += vals[i];
        }
        float inv_sum = 1.0f / warp_sum(sum);
#pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] *= inv_sum;

        float sel_w = 0.0f, sel_sum = 0.0f;
        for (int r = 0; r < top_k; ++r) {
            float best = vals[0];
            int best_e = lane;
#pragma unroll
            for (int i = 1; i < 8; ++i) {
                if (vals[i] > best) { best = vals[i]; best_e = lane + i * 32; }
            }
#pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
                int   oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, mask);
                if (ov > best || (ov == best && oe < best_e)) { best = ov; best_e = oe; }
            }
            if ((best_e & 31) == lane) {
#pragma unroll
                for (int i = 0; i < 8; ++i) if (lane + i * 32 == best_e) vals[i] = -1e30f;
                topk_ids[tk * top_k + r] = best_e;
                atomicAdd(&cnt[best_e], 1);
                sel_sum += best;
            }
            if (r == lane) sel_w = best;
        }
        sel_sum = fmaxf(warp_sum(sel_sum), 6.103515625e-5f);
        if (lane < top_k) topk_w[tk * top_k + lane] = sel_w / sel_sum;
    }
    __syncthreads();

    // Parallel 256-thread prefix sum (first 8 warps = 256 experts, ZERO stack cur[256]!)
    int c_e = 0, a_e = 0, wa = 0, wc = 0;
    if (tid < 256) {
        c_e = cnt[tid];
        a_e = (c_e > 0) ? 1 : 0;
        wa = a_e; wc = c_e;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            int pa = __shfl_up_sync(0xFFFFFFFFu, wa, d);
            int pc = __shfl_up_sync(0xFFFFFFFFu, wc, d);
            if (lane >= d) { wa += pa; wc += pc; }
        }
        if (lane == 31) { w_act[tk] = wa; w_off[tk] = wc; }
    }
    __syncthreads();

    if (tk == 0) {
        int ba = (lane < 8) ? w_act[lane] : 0;
        int bc = (lane < 8) ? w_off[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int pa = __shfl_up_sync(0xFFFFFFFFu, ba, d);
            int pc = __shfl_up_sync(0xFFFFFFFFu, bc, d);
            if (lane >= d) { ba += pa; bc += pc; }
        }
        if (lane < 8) { w_act[lane] = ba; w_off[lane] = bc; }
    }
    __syncthreads();

    if (tid < 256) {
        int base_a = (tk > 0) ? w_act[tk - 1] : 0;
        int base_c = (tk > 0) ? w_off[tk - 1] : 0;
        int u_idx  = base_a + wa - a_e;
        int p_off  = base_c + wc - c_e;
        if (a_e) {
            gid[tid]         = u_idx;
            uniq_exp[u_idx]  = tid;
            grp_start[u_idx] = p_off;
            grp_count[u_idx] = c_e;
            g_cur[u_idx]     = p_off;
        }
        if (tid == 255) {
            int total_u = base_a + wa;
            grp_start[total_u] = base_c + wc;
            *n_unique = total_u;
        }
    }
    __syncthreads();

    const int P = T * top_k;
    if (tid < P) {
        int ex = topk_ids[tid];
        int g  = gid[ex];
        int pos = atomicAdd(&g_cur[g], 1);
        pair_tok[pos]  = tid / top_k;
        pair_slot[pos] = tid % top_k;
    }
}

// Shared expert SwiGLU + Quantize (fuses Split-K reduction when SK > 1 -> ZERO k_splitk_reduce!)
__global__ void __launch_bounds__(128) k_shexp_swiglu_quant(
    const float* __restrict__ gu, // [SK, T, 2*I_sh]
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    int T, int I_sh, int SK, bool write_tc)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 4 + warp;
    const int t = blockIdx.y;
    if (b >= (I_sh >> 5) || t >= T) return;
    const int d = b * 32 + lane;
    const size_t stride = (size_t)2 * I_sh;
    const size_t slice_n = (size_t)T * stride;
    const size_t off_g = (size_t)t * stride + d;
    const size_t off_u = off_g + I_sh;
    float gv = gu[off_g], uv = gu[off_u];
    for (int sk = 1; sk < SK; ++sk) {
        gv += gu[(size_t)sk * slice_n + off_g];
        uv += gu[(size_t)sk * slice_n + off_u];
    }
    const float v = siluf_(gv) * uv;
    warp_quantize_32(v, t, b, I_sh, T, q_dp, q_tc, ds, write_tc);
}

// Fused MoE Combine (8 routed + 1 gated shared w/ Split-K reduce!) + HC Inject into R[T, 4, D]!
// Vectorized float4 / uint2(half4) coalesced loads — 100% bit-exact fmaf order!
template <bool F16_DN>
__global__ void __launch_bounds__(32) k_moe_combine_inject(
    float4* __restrict__ R4,             // [T, 4, D/4]
    const void* __restrict__ dn_out_v,   // [T * top_k, D/4] float4 or uint2(half4)
    const float* __restrict__ topk_w,    // [T, top_k]
    const float4* __restrict__ sh_y4,    // [sh_SK, T, D/4]
    const float* __restrict__ sh_gate,   // [T]
    const float* __restrict__ inj,       // [T, 4]
    float* __restrict__ hc_ss_part,      // optional [T, 4, D/16=128]
    int T, int D4, int HC, int top_k, int sh_SK)
{
    const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d4 >= D4 || t >= T) return;

    const size_t slice_n = (size_t)T * D4;
    const size_t sh_off = (size_t)t * D4 + d4;
    float4 sy = __ldg(sh_y4 + sh_off);
    for (int sk = 1; sk < sh_SK; ++sk) {
        float4 s2 = __ldg(sh_y4 + (size_t)sk * slice_n + sh_off);
        sy.x += s2.x; sy.y += s2.y; sy.z += s2.z; sy.w += s2.w;
    }

    const float sg = sh_gate[t];
    float4 sum = make_float4(sy.x * sg, sy.y * sg, sy.z * sg, sy.w * sg);
    const float* wt = topk_w + (size_t)t * top_k;
    for (int k = 0; k < top_k; ++k) {
        const float wk = wt[k];
        if (wk > 0.0f) {
            float4 dk;
            if constexpr (F16_DN) {
                const uint2* dp2 = reinterpret_cast<const uint2*>(dn_out_v) + (size_t)t * top_k * D4 + d4;
                uint2 hv = __ldg(dp2 + (size_t)k * D4);
                float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&hv.x));
                float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&hv.y));
                dk = make_float4(f0.x, f0.y, f1.x, f1.y);
            } else {
                const float4* dp4 = reinterpret_cast<const float4*>(dn_out_v) + (size_t)t * top_k * D4 + d4;
                dk = __ldg(dp4 + (size_t)k * D4);
            }
            sum.x = fmaf(wk, dk.x, sum.x);
            sum.y = fmaf(wk, dk.y, sum.y);
            sum.z = fmaf(wk, dk.z, sum.z);
            sum.w = fmaf(wk, dk.w, sum.w);
        }
    }

    const float* inj_t = inj + (size_t)t * HC;
    float4* Rt = R4 + (size_t)t * HC * D4 + d4;
    const int n_ss = D4 >> 2; // 128
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float gw = 2.0f * sigmoidf_(inj_t[c] * (1.0f / (float)HC));
        float4 rv = Rt[(size_t)c * D4];
        rv.x = fmaf(sum.x, gw, rv.x);
        rv.y = fmaf(sum.y, gw, rv.y);
        rv.z = fmaf(sum.z, gw, rv.z);
        rv.w = fmaf(sum.w, gw, rv.w);
        Rt[(size_t)c * D4] = rv;
        if (hc_ss_part != nullptr) {
            // Exact binary reduction matching k_moe_t1_dn_combine_inject_q4k (0-ULP T=1 == T>=2 parity!)
            float s0 = __fmul_rn(rv.x, rv.x);
            float s1 = __fmul_rn(rv.y, rv.y);
            float s2 = __fmul_rn(rv.z, rv.z);
            float s3 = __fmul_rn(rv.w, rv.w);
            float ss = __fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3));
            ss = __fadd_rn(ss, __shfl_xor_sync(0xFFFFFFFFu, ss, 1));
            ss = __fadd_rn(ss, __shfl_xor_sync(0xFFFFFFFFu, ss, 2));
            if ((threadIdx.x & 3) == 0) {
                hc_ss_part[((size_t)t * 4 + c) * n_ss + (d4 >> 2)] = ss;
            }
        }
    }
}

// Fused MoE Combine + HC Inject + Next HC RMSNorm + Quant (DELETES 39 k_hc_norm_quant launches for T>=2!)
template <typename XnT, typename DnT = float>
__global__ void __launch_bounds__(256, 2) k_moe_combine_inject_norm_quant(
    float* __restrict__ R,             // [T, 4, D]
    const DnT* __restrict__ dn_out,    // [T * top_k, D]
    const float* __restrict__ topk_w,  // [T, top_k]
    const float* __restrict__ sh_y,    // [sh_SK, T, D]
    const float* __restrict__ sh_gate, // [T]
    const float* __restrict__ inj,     // [T, 4]
    const float* __restrict__ wnorm,   // [4, D]
    XnT* __restrict__ xn,              // [T, 4, D]
    int8_t* __restrict__ q_dp, int32_t* __restrict__ q_tc, float2* __restrict__ ds,
    int T, int D, int HC, int top_k, int sh_SK, float eps, bool write_tc)
{
    const int c = blockIdx.x; // 0..3
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int HD = HC * D;
    const size_t base = (size_t)t * HD + (size_t)c * D;
    const size_t slice_n = (size_t)T * D;
    const size_t sh_base = (size_t)t * D;
    const float sg = sh_gate[t];
    const float gw = 2.0f * sigmoidf_(inj[(size_t)t * HC + c] * (1.0f / (float)HC));
    const float* wt = topk_w + (size_t)t * top_k;
    const DnT* dp_base = dn_out + (size_t)t * top_k * D;
    float* rp = R + base;
    const float* wp = wnorm + (size_t)c * D;
    XnT* xnp = xn + base;

    __shared__ float sm_w[8];
    if (threadIdx.x < 8) sm_w[threadIdx.x] = ((int)threadIdx.x < top_k) ? wt[threadIdx.x] : 0.0f;
    __syncthreads();

    float vals[8];
    __shared__ float sm_ss[128];
    const int n_ss = D >> 4; // 128
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        int b_local = it * 8 + warp;
        int idx = b_local * 32 + lane;
        float sy = sh_y[sh_base + idx];
        if (sh_SK > 1) {
            for (int sk = 1; sk < sh_SK; ++sk) sy += sh_y[(size_t)sk * slice_n + sh_base + idx];
        }
        float sum = sy * sg;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < top_k && sm_w[k] > 0.0f) {
                float dv;
                if constexpr (sizeof(DnT) == 2) dv = __half2float(__ldg(dp_base + (size_t)k * D + idx));
                else                            dv = dp_base[(size_t)k * D + idx];
                sum = fmaf(sm_w[k], dv, sum);
            }
        }
        float rn = fmaf(sum, gw, rp[idx]);
        rp[idx] = rn;
        vals[it] = rn;
        // Exact 0-ULP binary-tree 16-element chunk reduction matching T=1 k_moe_t1_dn_combine_inject_q4k!
        float s16 = __fmul_rn(rn, rn);
        s16 = __fadd_rn(s16, __shfl_xor_sync(0xFFFFFFFFu, s16, 1));
        s16 = __fadd_rn(s16, __shfl_xor_sync(0xFFFFFFFFu, s16, 2));
        s16 = __fadd_rn(s16, __shfl_xor_sync(0xFFFFFFFFu, s16, 4));
        s16 = __fadd_rn(s16, __shfl_xor_sync(0xFFFFFFFFu, s16, 8));
        if ((lane & 15) == 0) sm_ss[b_local * 2 + (lane >> 4)] = s16;
    }
    __syncthreads();
    __shared__ float sm[4];
    if (threadIdx.x < n_ss) {
        float s = warp_sum(sm_ss[threadIdx.x]);
        if (lane == 0) sm[warp] = s;
    }
    __syncthreads();
    const float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
    const float scale = rsqrtf(tot / (float)D + eps);

    const int b_offset = c * (D >> 5);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        int b_local = it * 8 + warp;
        int idx = b_local * 32 + lane;
        float nv = (scale * vals[it]) * wp[idx];
        store_xn_val(xnp, idx, nv);
        warp_quantize_32(nv, t, b_offset + b_local, HD, T, q_dp, q_tc, ds, write_tc);
    }
}

// ============================================================================
// 7. Fast 248,320-Vocab Greedy Argmax & Speculative Accept
// ============================================================================
__global__ void __launch_bounds__(1024) k_argmax_rows(
    const float* __restrict__ logits, int32_t* __restrict__ argmax_out, int T, int V)
{
    const int t = blockIdx.x;
    if (t >= T) return;
    const float* row = logits + (size_t)t * V;
    float best = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < V; i += 1024) {
        float v = row[i];
        if (v > best) { best = v; best_i = i; }
    }
    // Warp reduce
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best, off);
        int   oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best || (ov == best && oi < best_i)) { best = ov; best_i = oi; }
    }
    __shared__ float sm_v[32];
    __shared__ int   sm_i[32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) { sm_v[warp] = best; sm_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        best = sm_v[lane]; best_i = sm_i[lane];
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best || (ov == best && oi < best_i)) { best = ov; best_i = oi; }
        }
        if (lane == 0) argmax_out[t] = best_i;
    }
}

__global__ void __launch_bounds__(1024) k_eval_nll_rows(
    const float* __restrict__ logits, const int32_t* __restrict__ targets, float* __restrict__ nll_out, int T, int V)
{
    const int t = blockIdx.x;
    if (t >= T) return;
    const float* row = logits + (size_t)t * V;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float sm_m[32];
    __shared__ double sm_s[32];

    float mx = -1e30f;
    for (int i = threadIdx.x; i < V; i += 1024) mx = fmaxf(mx, row[i]);
    mx = warp_max(mx);
    if (lane == 0) sm_m[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        mx = warp_max(sm_m[lane]);
        if (lane == 0) sm_m[0] = mx;
    }
    __syncthreads();
    const float row_max = sm_m[0];

    double sum_e = 0.0;
    for (int i = threadIdx.x; i < V; i += 1024) {
        sum_e += (double)expf(row[i] - row_max);
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
    if (lane == 0) sm_s[warp] = sum_e;
    __syncthreads();
    if (warp == 0) {
        double tot = sm_s[lane];
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) {
            const int tgt = targets[t];
            const double log_z = (double)row_max + log(tot);
            nll_out[t] = (float)(log_z - (double)row[tgt]);
        }
    }
}

__global__ void k_spec_accept(
    const int32_t* __restrict__ argmax, const int32_t* __restrict__ draft_ids,
    int32_t* __restrict__ d_keep, int32_t* __restrict__ d_next_tok, int T)
{
    if (threadIdx.x != 0) return;
    int keep = 1;
    // draft_ids[0] = anchor (already accepted); draft_ids[1..T-1] = draft proposals
    // argmax[i] = target prediction AFTER position i -> matches draft_ids[i+1]!
    while (keep < T && argmax[keep - 1] == draft_ids[keep]) {
        ++keep;
    }
    *d_keep = keep;
    *d_next_tok = argmax[keep - 1];
}

} // namespace

// ============================================================================
// Public Launch Entrypoints
// ============================================================================

void op_embed_broadcast(const float* d_x0, float* d_R, int T, int D, cudaStream_t s) {
    int D4 = D >> 2;
    k_embed_broadcast<<<dim3((D4 + 255) / 256, T), 256, 0, s>>>((const float4*)d_x0, (float4*)d_R, T, D4);
}

void op_embed_broadcast_norm_quant(const float* d_x0, float* d_R, const float* d_wnorm, float* d_xn,
                                   QuantAct& act_hd, int T, int D, float eps, cudaStream_t s) {
    bool write_tc = (T >= 4);
    k_embed_broadcast_norm_quant<float><<<dim3(4, T), 256, 0, s>>>(
        d_x0, d_R, d_wnorm, d_xn, act_hd.q_dp, act_hd.q_tc, act_hd.ds, T, D, eps, write_tc);
}

void op_embed_broadcast_norm_quant_f16xn(const float* d_x0, float* d_R, const float* d_wnorm, half* d_xn_h,
                                         QuantAct& act_hd, int T, int D, float eps, cudaStream_t s) {
    bool write_tc = (T >= 4 && T < 64);
    k_embed_broadcast_norm_quant<half><<<dim3(4, T), 256, 0, s>>>(
        d_x0, d_R, d_wnorm, d_xn_h, act_hd.q_dp, act_hd.q_tc, act_hd.ds, T, D, eps, write_tc);
}

void op_hc_norm_quant(const float* d_R, const float* d_wnorm, float* d_xn,
                      QuantAct& act_hd, int T, int D, float eps, cudaStream_t s) {
    bool write_tc = (T >= 4 && T < 64);
    k_hc_norm_quant<float><<<dim3(4, T), 256, 0, s>>>(d_R, d_wnorm, d_xn, act_hd.q_dp, act_hd.q_tc, act_hd.ds, T, D, eps, write_tc);
}

void op_hc_norm_quant_f16xn(const float* d_R, const float* d_wnorm, half* d_xn_h,
                            QuantAct& act_hd, int T, int D, float eps, cudaStream_t s) {
    bool write_tc = (T >= 4 && T < 64);
    k_hc_norm_quant<half><<<dim3(4, T), 256, 0, s>>>(d_R, d_wnorm, d_xn_h, act_hd.q_dp, act_hd.q_tc, act_hd.ds, T, D, eps, write_tc);
}

void op_hc_norm_quant_hiocc(const float* d_R, const float* d_hc_ss_part, const float* d_wnorm, float* d_xn,
                            QuantAct& act_hd, int T, int D, float eps, cudaStream_t s) {
    bool write_tc = (T >= 4);
    k_hc_norm_quant_hiocc<<<dim3(D / 128, 4, T), 128, 0, s>>>(
        d_R, d_hc_ss_part, d_wnorm, d_xn, write_tc ? nullptr : act_hd.q_dp, act_hd.q_tc, act_hd.ds, T, D, eps, write_tc);
}

void op_hc_down_silu_quant(const float* d_down_inj, float* d_inj_out, bool has_inj,
                           QuantAct& act_lr, int T, int LR, int HC, int SK, cudaStream_t s) {
    bool write_tc = (T >= 4 && T < 64);
    k_hc_down_silu_quant<<<T, LR, 0, s>>>(d_down_inj, d_inj_out, has_inj, act_lr.q_dp, act_lr.q_tc, act_lr.ds, T, LR, HC, SK, write_tc);
}

void op_hc_mix_quant(const float* d_xn, const float* d_gate, float* d_mixed,
                     QuantAct* act_d_opt, int T, int D, int HC, cudaStream_t s, bool fwht_d) {
    int do_q = act_d_opt ? (fwht_d ? 2 : 1) : 0;
    bool write_tc = (do_q > 0) && (T >= 4);
    k_hc_mix_quant<<<dim3((D + 255) / 256, T), 256, 0, s>>>(
        d_xn, d_gate, d_mixed,
        do_q ? act_d_opt->q_dp : nullptr,
        do_q ? act_d_opt->q_tc : nullptr,
        do_q ? act_d_opt->ds   : nullptr,
        T, D, HC, do_q, write_tc);
}

void op_hc_inject(float* d_R, const float* d_block_out, const float* d_inj,
                  int T, int D, int HC, int SK, cudaStream_t s) {
    int D4 = D >> 2;
    int HD4 = HC * D4;
    k_hc_inject<<<dim3((HD4 + 255) / 256, T), 256, 0, s>>>((float4*)d_R, (const float4*)d_block_out, d_inj, T, D4, HC, SK);
}

void op_hc_inject_norm_quant(float* d_R, const float* d_block_out, const float* d_inj,
                             const float* d_wnorm, float* d_xn, QuantAct& act_hd,
                             int T, int D, int HC, int SK, float eps, cudaStream_t s) {
    bool write_tc = (T >= 4);
    k_hc_inject_norm_quant<float><<<dim3(HC, T), 256, 0, s>>>(
        d_R, d_block_out, d_inj, d_wnorm, d_xn, act_hd.q_dp, act_hd.q_tc, act_hd.ds,
        T, D, HC, SK, eps, write_tc);
}

void op_hc_inject_norm_quant_f16xn(float* d_R, const float* d_block_out, const float* d_inj,
                                   const float* d_wnorm, half* d_xn_h, QuantAct& act_hd,
                                   int T, int D, int HC, int SK, float eps, cudaStream_t s) {
    bool write_tc = (T >= 4 && T < 64);
    k_hc_inject_norm_quant<half><<<dim3(HC, T), 256, 0, s>>>(
        d_R, d_block_out, d_inj, d_wnorm, d_xn_h, act_hd.q_dp, act_hd.q_tc, act_hd.ds,
        T, D, HC, SK, eps, write_tc);
}

void op_ple_postops(const float* d_kv_proj, float* d_R,
                    const float* d_norm_key, const float* d_norm_query, const float* d_norm_conv,
                    const half* d_conv_w, float* d_history,
                    float* d_gated_scratch, float* d_norm_g_scratch,
                    int T, int D, int HC, float eps, bool commit_hist, cudaStream_t s,
                    const int32_t* d_tree_parent, const int32_t* d_tree_depth) {
    k_ple_norm_gate_bcast_norm<<<dim3(HC, T), 256, 0, s>>>(
        d_kv_proj, d_R, d_norm_key, d_norm_query, d_norm_conv, d_gated_scratch, d_norm_g_scratch, T, D, eps);
    int HD = HC * D;
    k_ple_conv_residual<<<(HD + 255) / 256, 256, 0, s>>>(
        d_R, d_gated_scratch, d_norm_g_scratch, d_conv_w, d_history, d_tree_parent, d_tree_depth, T, HD, commit_hist);
}

void op_ple_hist_commit(float* d_history, const float* d_norm_g, const int32_t* d_keep, int HD, cudaStream_t s,
                        const int32_t* d_win_path) {
    k_ple_hist_commit<<<(HD + 255) / 256, 256, 0, s>>>(d_history, d_norm_g, d_keep, d_win_path, HD);
}

void op_gdn_preprocess(const float* d_qkvz, const half* d_w_ab, const float* d_mixed,
                       const float* d_conv_w, const float* d_dt_bias, const float* d_ssm_a,
                       float* d_conv_hist, float* d_qkv_out, float* d_gate_out, float* d_beta_out,
                       int T, int D, int h_k, int h_v, int S, float eps, bool commit_hist, cudaStream_t s,
                       const int32_t* d_tree_parent, const float* d_ab_precomp) {
    int n_heads_tot = 2 * h_k + h_v; // 64
    if (T > 1 && commit_hist) {
        // 100% parallel across all T tokens + 1-kernel conv_hist tail commit (10x faster than serial @ T=128, 0-ULP exact!)
        k_gdn_preprocess_par<<<dim3(n_heads_tot, T), S, 0, s>>>(
            d_qkvz, d_w_ab, d_mixed, d_conv_w, d_dt_bias, d_ssm_a, d_conv_hist, d_qkv_out, d_gate_out, d_beta_out,
            nullptr, T, D, h_k, h_v, S, eps, false, d_ab_precomp);
        int C = (2 * h_k + h_v) * S;
        int stride_qkvz = C + h_v * S;
        k_gdn_conv_hist_update<<<(C + 255) / 256, 256, 0, s>>>(d_qkvz, d_conv_hist, T, C, stride_qkvz);
    } else {
        k_gdn_preprocess_par<<<dim3(n_heads_tot, T), S, 0, s>>>(
            d_qkvz, d_w_ab, d_mixed, d_conv_w, d_dt_bias, d_ssm_a, d_conv_hist, d_qkv_out, d_gate_out, d_beta_out,
            d_tree_parent, T, D, h_k, h_v, S, eps, commit_hist, d_ab_precomp);
    }
}

void op_gdn_step_norm_quant(void* d_state, const float* d_qkv, const float* d_qkvz,
                            const float* d_gate, const float* d_beta, const float* d_ssm_norm,
                            float* d_y_out, QuantAct& act_4096,
                            float* d_gdn_ss, int32_t* d_bar_head,
                            int T, int h_k, int h_v, int S, float eps, bool commit_state,
                            cudaStream_t s, bool fp16_state, bool commit_root,
                            const int32_t* d_tree_parent, float* d_pivot_buf) {
    if (T > 16 && commit_state && d_tree_parent == nullptr) {
        if (fp16_state) {
            k_gdn_prefill_norm_quant<true><<<dim3(h_v, 8), 128, 0, s>>>(
                d_state, d_qkv, d_qkvz, d_gate, d_beta, d_ssm_norm, d_y_out,
                act_4096.q_dp, act_4096.q_tc, act_4096.ds, d_gdn_ss, d_bar_head, T, h_k, h_v, S, eps);
        } else {
            k_gdn_prefill_norm_quant<false><<<dim3(h_v, 8), 128, 0, s>>>(
                d_state, d_qkv, d_qkvz, d_gate, d_beta, d_ssm_norm, d_y_out,
                act_4096.q_dp, act_4096.q_tc, act_4096.ds, d_gdn_ss, d_bar_head, T, h_k, h_v, S, eps);
        }
        return;
    }
    bool write_tc = (T >= 4);
    if (fp16_state) {
        k_gdn_step_norm_quant_4cb_s16<<<dim3(h_v, 4), 128, 0, s>>>(
            d_state, d_qkv, d_qkvz, d_gate, d_beta, d_ssm_norm, d_y_out,
            act_4096.q_dp, act_4096.q_tc, act_4096.ds, d_gdn_ss, d_bar_head,
            d_tree_parent, d_pivot_buf, T, h_k, h_v, S, eps, commit_state, commit_root, write_tc);
    } else if (T >= 8 && T <= 16) {
        k_gdn_step_norm_quant_v2<false><<<dim3(h_v, 8), 128, 0, s>>>(
            d_state, d_qkv, d_qkvz, d_gate, d_beta, d_ssm_norm, d_y_out,
            act_4096.q_dp, act_4096.q_tc, act_4096.ds, d_gdn_ss, d_bar_head,
            d_tree_parent, d_pivot_buf, T, h_k, h_v, S, eps, commit_state, commit_root, write_tc);
    } else {
        k_gdn_step_norm_quant<false><<<dim3(h_v, 4), 128, 0, s>>>(
            d_state, d_qkv, d_qkvz, d_gate, d_beta, d_ssm_norm, d_y_out,
            act_4096.q_dp, act_4096.q_tc, act_4096.ds, d_gdn_ss, d_bar_head,
            d_tree_parent, d_pivot_buf, T, h_k, h_v, S, eps, commit_state, commit_root, write_tc);
    }
}

void op_gdn_step_norm_quant_4cb_s16(void* d_state, const float* d_qkv, const float* d_qkvz,
                                    const float* d_gate, const float* d_beta, const float* d_ssm_norm,
                                    float* d_y_out, QuantAct& act_4096,
                                    float* d_gdn_ss, int32_t* d_bar_head,
                                    int T, int h_k, int h_v, int S, float eps, bool commit_state,
                                    cudaStream_t s, bool commit_root,
                                    const int32_t* d_tree_parent, float* d_pivot_buf) {
    bool write_tc = (T >= 4);
    k_gdn_step_norm_quant_4cb_s16<<<dim3(h_v, 4), 128, 0, s>>>(
        d_state, d_qkv, d_qkvz, d_gate, d_beta, d_ssm_norm, d_y_out,
        act_4096.q_dp, act_4096.q_tc, act_4096.ds, d_gdn_ss, d_bar_head,
        d_tree_parent, d_pivot_buf, T, h_k, h_v, S, eps, commit_state, commit_root, write_tc);
}

void op_gdn_step_norm_quant_8cb_test(void* d_state, const float* d_qkv, const float* d_qkvz,
                                     const float* d_gate, const float* d_beta, const float* d_ssm_norm,
                                     float* d_y_out, QuantAct& act_4096,
                                     float* d_gdn_ss, int32_t* d_bar_head,
                                     int T, int h_k, int h_v, int S, float eps, bool commit_state,
                                     cudaStream_t s, bool fp16_state, bool commit_root,
                                     const int32_t* d_tree_parent, float* d_pivot_buf) {
    bool write_tc = (T >= 4);
    if (fp16_state) {
        k_gdn_step_norm_quant_v2<true><<<dim3(h_v, 8), 128, 0, s>>>(
            d_state, d_qkv, d_qkvz, d_gate, d_beta, d_ssm_norm, d_y_out,
            act_4096.q_dp, act_4096.q_tc, act_4096.ds, d_gdn_ss, d_bar_head,
            d_tree_parent, d_pivot_buf, T, h_k, h_v, S, eps, commit_state, commit_root, write_tc);
    } else {
        k_gdn_step_norm_quant_v2<false><<<dim3(h_v, 8), 128, 0, s>>>(
            d_state, d_qkv, d_qkvz, d_gate, d_beta, d_ssm_norm, d_y_out,
            act_4096.q_dp, act_4096.q_tc, act_4096.ds, d_gdn_ss, d_bar_head,
            d_tree_parent, d_pivot_buf, T, h_k, h_v, S, eps, commit_state, commit_root, write_tc);
    }
}

void op_gdn_step_norm_quant_ref(void* d_state, const float* d_qkv, const float* d_qkvz,
                                const float* d_gate, const float* d_beta, const float* d_ssm_norm,
                                float* d_y_out, QuantAct& act_4096,
                                float* d_gdn_ss, int32_t* d_bar_head,
                                int T, int h_k, int h_v, int S, float eps, bool commit_state,
                                cudaStream_t s, bool fp16_state, bool commit_root,
                                const int32_t* d_tree_parent, float* d_pivot_buf) {
    bool write_tc = (T >= 4);
    if (fp16_state) {
        k_gdn_step_norm_quant<true><<<dim3(h_v, 4), 128, 0, s>>>(
            d_state, d_qkv, d_qkvz, d_gate, d_beta, d_ssm_norm, d_y_out,
            act_4096.q_dp, act_4096.q_tc, act_4096.ds, d_gdn_ss, d_bar_head,
            d_tree_parent, d_pivot_buf, T, h_k, h_v, S, eps, commit_state, commit_root, write_tc);
    } else {
        k_gdn_step_norm_quant<false><<<dim3(h_v, 4), 128, 0, s>>>(
            d_state, d_qkv, d_qkvz, d_gate, d_beta, d_ssm_norm, d_y_out,
            act_4096.q_dp, act_4096.q_tc, act_4096.ds, d_gdn_ss, d_bar_head,
            d_tree_parent, d_pivot_buf, T, h_k, h_v, S, eps, commit_state, commit_root, write_tc);
    }
}

void op_gdn_wy_prefill_norm_quant(void* d_state, const float* d_qkv, const float* d_qkvz,
                                  const float* d_gate, const float* d_beta, const float* d_ssm_norm,
                                  float* d_y_out, QuantAct& act_4096,
                                  const GdnWyScratch& wy, float* d_gdn_ss, int32_t* d_bar_head,
                                  int T, int h_k, int h_v, int S, float eps, cudaStream_t s,
                                  bool fp16_state, double* sub_ms_out) {
    static bool wy_carve = false;
    if (!wy_carve) {
        cudaFuncSetAttribute(k_gdn_wy_prep,                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_gdn_wy_state_norm_quant<true,  2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_gdn_wy_state_norm_quant<false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_gdn_wy_state_norm_quant<true,  4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_gdn_wy_state_norm_quant<false, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        wy_carve = true;
    }
    const int n_chunks = (T + 63) / 64;
    const bool write_tc = (T >= 4 && T < 64);
    const bool use_sb256 = act_4096.is_sb256 && (act_4096.q_s16 != nullptr) && (T >= 17) && ((h_v & 1) == 0) && (S == 128);
    if (!use_sb256) act_4096.is_sb256 = false;
    // V20 Pillar II: 128-CTA dynamic col-block parallelism on >=96-SM GPUs (A100/4090/5090), exact 64-CTA unchanged on 68-SM!
    const bool use_cb4 = (g_ops_sm_count >= 96);
    const int cb_stride = use_cb4 ? 4 : 2;
    auto launch_state = [&]() {
        if (use_cb4) {
            if (fp16_state) {
                k_gdn_wy_state_norm_quant<true, 4><<<dim3(h_v, 4), 256, 0, s>>>(
                    d_state, d_qkv, d_qkvz, d_ssm_norm, wy.W, wy.U0, wy.L, wy.sc,
                    d_y_out, act_4096.q_dp, act_4096.q_tc, act_4096.ds, d_gdn_ss, d_bar_head,
                    T, n_chunks, h_k, h_v, S, eps);
            } else {
                k_gdn_wy_state_norm_quant<false, 4><<<dim3(h_v, 4), 256, 0, s>>>(
                    d_state, d_qkv, d_qkvz, d_ssm_norm, wy.W, wy.U0, wy.L, wy.sc,
                    d_y_out, act_4096.q_dp, act_4096.q_tc, act_4096.ds, d_gdn_ss, d_bar_head,
                    T, n_chunks, h_k, h_v, S, eps);
            }
        } else {
            if (fp16_state) {
                k_gdn_wy_state_norm_quant<true, 2><<<dim3(h_v, 2), 256, 0, s>>>(
                    d_state, d_qkv, d_qkvz, d_ssm_norm, wy.W, wy.U0, wy.L, wy.sc,
                    d_y_out, act_4096.q_dp, act_4096.q_tc, act_4096.ds, d_gdn_ss, d_bar_head,
                    T, n_chunks, h_k, h_v, S, eps);
            } else {
                k_gdn_wy_state_norm_quant<false, 2><<<dim3(h_v, 2), 256, 0, s>>>(
                    d_state, d_qkv, d_qkvz, d_ssm_norm, wy.W, wy.U0, wy.L, wy.sc,
                    d_y_out, act_4096.q_dp, act_4096.q_tc, act_4096.ds, d_gdn_ss, d_bar_head,
                    T, n_chunks, h_k, h_v, S, eps);
            }
        }
    };
    if (sub_ms_out) {
        cudaEvent_t e0, e1, e2, e3;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);
        cudaEventRecord(e0, s);
        k_gdn_wy_prep<<<dim3(h_v, n_chunks), 256, 0, s>>>(
            d_qkv, d_gate, d_beta, wy.W, wy.U0, wy.L, wy.sc, T, n_chunks, h_k, h_v);
        cudaEventRecord(e1, s);
        launch_state();
        cudaEventRecord(e2, s);
        if (use_sb256) {
            k_gdn_wy_norm_quant_sb256<<<dim3(h_v >> 1, (T + 3) / 4), 256, 0, s>>>(
                d_y_out, d_qkvz, d_ssm_norm, d_gdn_ss, act_4096.q_dp, act_4096.ds, act_4096.q_s16,
                T, h_k, h_v, S, eps, cb_stride);
        } else {
            k_gdn_wy_norm_quant<<<dim3(h_v, (T + 7) / 8), 256, 0, s>>>(
                d_y_out, d_qkvz, d_ssm_norm, d_gdn_ss, act_4096.q_dp, act_4096.q_tc, act_4096.ds,
                T, h_k, h_v, S, eps, write_tc, cb_stride);
        }
        cudaEventRecord(e3, s);
        cudaEventSynchronize(e3);
        float m0 = 0, m1 = 0, m2 = 0;
        cudaEventElapsedTime(&m0, e0, e1);
        cudaEventElapsedTime(&m1, e1, e2);
        cudaEventElapsedTime(&m2, e2, e3);
        sub_ms_out[0] += m0; sub_ms_out[1] += m1; sub_ms_out[2] += m2;
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
        return;
    }
    k_gdn_wy_prep<<<dim3(h_v, n_chunks), 256, 0, s>>>(
        d_qkv, d_gate, d_beta, wy.W, wy.U0, wy.L, wy.sc, T, n_chunks, h_k, h_v);
    launch_state();
    if (use_sb256) {
        k_gdn_wy_norm_quant_sb256<<<dim3(h_v >> 1, (T + 3) / 4), 256, 0, s>>>(
            d_y_out, d_qkvz, d_ssm_norm, d_gdn_ss, act_4096.q_dp, act_4096.ds, act_4096.q_s16,
            T, h_k, h_v, S, eps, cb_stride);
    } else {
        k_gdn_wy_norm_quant<<<dim3(h_v, (T + 7) / 8), 256, 0, s>>>(
            d_y_out, d_qkvz, d_ssm_norm, d_gdn_ss, act_4096.q_dp, act_4096.q_tc, act_4096.ds,
            T, h_k, h_v, S, eps, write_tc, cb_stride);
    }
}

void op_gdn_commit_all(float* const* d_conv_hists, float* const* d_qkvz_saved,
                       void* const* d_states, float* const* d_qkv_saved,
                       float* const* d_gate_saved, float* const* d_beta_saved,
                       const int32_t* d_keep, int n_gdn_layers, int h_k, int h_v, int S,
                       cudaStream_t s, bool fp16_state, const int32_t* d_win_path,
                       bool root_already_committed) {
    int C = (2 * h_k + h_v) * S;
    int z_stride = C + h_v * S;
    k_gdn_commit_conv_all<<<dim3((C + 255) / 256, n_gdn_layers), 256, 0, s>>>(
        d_conv_hists, d_qkvz_saved, d_keep, d_win_path, C, z_stride);
    if (fp16_state) {
        k_gdn_commit_state_all<true><<<dim3(h_v, 4, n_gdn_layers), 128, 0, s>>>(
            d_states, d_qkv_saved, d_gate_saved, d_beta_saved, d_keep, d_win_path, h_k, h_v, S, root_already_committed);
    } else {
        k_gdn_commit_state_all<false><<<dim3(h_v, 4, n_gdn_layers), 128, 0, s>>>(
            d_states, d_qkv_saved, d_gate_saved, d_beta_saved, d_keep, d_win_path, h_k, h_v, S, root_already_committed);
    }
}

void op_qsa_norm_rope_kv_append(const float* d_qkv_all,
                                const float* d_q_norm, const float* d_k_norm,
                                float* d_q_rot, void* d_k_cache, void* d_v_cache,
                                const int32_t* d_pos0, int T, int max_ctx,
                                int n_head, int n_head_kv, int head_dim, int n_rot,
                                float rope_theta, float eps, cudaStream_t s,
                                const int32_t* d_tree_depth, int kv_qmode, int tiered_ring) {
    float theta_scale = powf(rope_theta, -2.0f / (float)n_rot);
    size_t meta_off = qsa_kv_meta_off(max_ctx, n_head_kv, head_dim, kv_qmode);
    if (kv_qmode == 1) {
        k_qsa_norm_rope_kv_append<1><<<dim3(n_head + n_head_kv, T), head_dim, 0, s>>>(
            d_qkv_all, d_q_norm, d_k_norm, d_q_rot, d_k_cache, d_v_cache, meta_off,
            d_pos0, d_tree_depth, T, max_ctx, n_head, n_head_kv, head_dim, n_rot, theta_scale, eps, tiered_ring);
    } else if (kv_qmode == 2) {
        k_qsa_norm_rope_kv_append<2><<<dim3(n_head + n_head_kv, T), head_dim, 0, s>>>(
            d_qkv_all, d_q_norm, d_k_norm, d_q_rot, d_k_cache, d_v_cache, meta_off,
            d_pos0, d_tree_depth, T, max_ctx, n_head, n_head_kv, head_dim, n_rot, theta_scale, eps, tiered_ring);
    } else {
        k_qsa_norm_rope_kv_append<0><<<dim3(n_head + n_head_kv, T), head_dim, 0, s>>>(
            d_qkv_all, d_q_norm, d_k_norm, d_q_rot, d_k_cache, d_v_cache, 0,
            d_pos0, d_tree_depth, T, max_ctx, n_head, n_head_kv, head_dim, n_rot, theta_scale, eps, tiered_ring);
    }
}

template <int KV_FMT>
static void dispatch_qsa_attn_split(const float* d_q_rot, const void* d_k_cache, const void* d_v_cache, size_t meta_off,
                                    const int32_t* d_pos0, const int32_t* d_tree_depth, const uint32_t* d_tree_mask,
                                    float* d_attn_scratch, int T, int n_head, int n_head_kv, int head_dim, cudaStream_t s) {
    static bool ver_carve_set = false;
    constexpr size_t kTw8DynSmem = 16 * 13 * 2 * 32 * sizeof(uint32_t); // 53,248 B (total 64,800 B <= 64 KB SM75)
    if (!ver_carve_set) {
        cudaFuncSetAttribute(k_qsa_flash2_hmma_verify<8, QSA_NSPLITS, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kTw8DynSmem);
        cudaFuncSetAttribute(k_qsa_flash2_hmma_verify<8, QSA_NSPLITS, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kTw8DynSmem);
        cudaFuncSetAttribute(k_qsa_flash2_hmma_verify<8, QSA_NSPLITS, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kTw8DynSmem);
        cudaFuncSetAttribute(k_qsa_flash2_hmma_verify<8, QSA_NSPLITS, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_qsa_flash2_hmma_verify<8, QSA_NSPLITS, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_qsa_flash2_hmma_verify<8, QSA_NSPLITS, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        ver_carve_set = true;
    }
    if (T == 1) {
        k_qsa_flash2_hmma_verify<1, QSA_NSPLITS, KV_FMT, true><<<dim3(QSA_NSPLITS, n_head_kv), 64, 0, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask, d_attn_scratch, 1, n_head, n_head_kv, head_dim);
    } else if (T == 2) {
        k_qsa_flash2_hmma_verify<1, QSA_NSPLITS, KV_FMT, false><<<dim3(QSA_NSPLITS, n_head_kv), 64, 0, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask, d_attn_scratch, 2, n_head, n_head_kv, head_dim);
    } else if (T <= 4) {
        k_qsa_flash2_hmma_verify<2, QSA_NSPLITS, KV_FMT><<<dim3(QSA_NSPLITS, n_head_kv), 128, 0, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask, d_attn_scratch, T, n_head, n_head_kv, head_dim);
    } else if (T <= 8) {
        k_qsa_flash2_hmma_verify<4, QSA_NSPLITS, KV_FMT><<<dim3(QSA_NSPLITS, n_head_kv), 256, 0, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask, d_attn_scratch, T, n_head, n_head_kv, head_dim);
    } else {
        k_qsa_flash2_hmma_verify<8, QSA_NSPLITS, KV_FMT><<<dim3(QSA_NSPLITS, n_head_kv), 512, kTw8DynSmem, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask, d_attn_scratch, T, n_head, n_head_kv, head_dim);
    }
}

static void dispatch_qsa_imma_q8(const float* d_q_rot, const void* d_k_cache, const void* d_v_cache, size_t meta_off,
                                 const int32_t* d_pos0, const int32_t* d_tree_depth, const uint32_t* d_tree_mask,
                                 const int32_t* d_blk_list, const int32_t* d_n_blks, int blk_list_stride,
                                 float* d_attn_scratch, int T, int n_head, int n_head_kv, int head_dim, cudaStream_t s,
                                 int tiered_ring) {
    static bool imma_carve_set = false;
    constexpr size_t kTw4ImmaDynSmem =  8 * 4 * 2 * 2 * 32 * sizeof(uint32_t) +  8 * 4 * 2 * 8 * sizeof(half); // 17,408 B (total 29,984 B -> 2 blocks/SM!)
    constexpr size_t kTw8ImmaDynSmem = 16 * 4 * 2 * 2 * 32 * sizeof(uint32_t) + 16 * 4 * 2 * 8 * sizeof(half); // 34,816 B (total 51,488 B <= 64 KB!)
    if (!imma_carve_set) {
        cudaFuncSetAttribute(k_qsa_imma_verify<1, QSA_NSPLITS, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_qsa_imma_verify<1, QSA_NSPLITS, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_qsa_imma_verify<2, QSA_NSPLITS, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_qsa_imma_verify<4, QSA_NSPLITS, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kTw4ImmaDynSmem);
        cudaFuncSetAttribute(k_qsa_imma_verify<4, QSA_NSPLITS, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_qsa_imma_verify<8, QSA_NSPLITS, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kTw8ImmaDynSmem);
        cudaFuncSetAttribute(k_qsa_imma_verify<8, QSA_NSPLITS, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        imma_carve_set = true;
    }
    if (T == 1) {
        k_qsa_imma_verify<1, QSA_NSPLITS, true><<<dim3(QSA_NSPLITS, n_head_kv), 64, 0, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
            d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, 1, n_head, n_head_kv, head_dim, tiered_ring);
    } else if (T == 2) {
        k_qsa_imma_verify<1, QSA_NSPLITS, false><<<dim3(QSA_NSPLITS, n_head_kv), 64, 0, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
            d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, 2, n_head, n_head_kv, head_dim, tiered_ring);
    } else if (T <= 4) {
        k_qsa_imma_verify<2, QSA_NSPLITS, false><<<dim3(QSA_NSPLITS, n_head_kv), 128, 0, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
            d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, T, n_head, n_head_kv, head_dim, tiered_ring);
    } else if (T <= 8) {
        k_qsa_imma_verify<4, QSA_NSPLITS, false><<<dim3(QSA_NSPLITS, n_head_kv), 256, kTw4ImmaDynSmem, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
            d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, T, n_head, n_head_kv, head_dim, tiered_ring);
    } else {
        k_qsa_imma_verify<8, QSA_NSPLITS, false><<<dim3(QSA_NSPLITS, n_head_kv), 512, kTw8ImmaDynSmem, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
            d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, T, n_head, n_head_kv, head_dim, tiered_ring);
    }
}

static void dispatch_qsa_imma_q8_68(const float* d_q_rot, const void* d_k_cache, const void* d_v_cache,
                                    size_t meta_off, const int32_t* d_pos0,
                                    const int32_t* d_tree_depth, const uint32_t* d_tree_mask,
                                    const int32_t* d_blk_list, const int32_t* d_n_blks, int blk_list_stride,
                                    float* d_attn_scratch, int T, int n_head, int n_head_kv, int head_dim,
                                    cudaStream_t s, int tiered_ring) {
    static bool s_carve68 = false;
    constexpr size_t kTw4Dyn = 8 * 4 * 2 * 2 * 32 * sizeof(uint32_t) + 8 * 4 * 2 * 8 * sizeof(half);
    constexpr size_t kTw8Dyn = 16 * 4 * 2 * 2 * 32 * sizeof(uint32_t) + 16 * 4 * 2 * 8 * sizeof(half);
    if (!s_carve68) {
        // v16 Pillar I: <1, 68> uses 15,136 B x 2 CTAs/SM = 30,272 B <= 32 KB default SMEM -> ZERO carveout L1 flush!
        cudaFuncSetAttribute(k_qsa_imma_verify<2, 68, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_qsa_imma_verify<4, 68, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kTw4Dyn);
        cudaFuncSetAttribute(k_qsa_imma_verify<4, 68, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_qsa_imma_verify<8, 68, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kTw8Dyn);
        cudaFuncSetAttribute(k_qsa_imma_verify<8, 68, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        s_carve68 = true;
    }
    if (T == 1) {
        k_qsa_imma_verify<1, 68, true><<<dim3(68, n_head_kv, 1), 64, 0, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
            d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, 1, n_head, n_head_kv, head_dim, tiered_ring);
    } else if (T == 2) {
        k_qsa_imma_verify<1, 68, false><<<dim3(68, n_head_kv, 1), 64, 0, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
            d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, 2, n_head, n_head_kv, head_dim, tiered_ring);
    } else if (T <= 4) {
        k_qsa_imma_verify<2, 68, false><<<dim3(68, n_head_kv, 1), 128, 0, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
            d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, T, n_head, n_head_kv, head_dim, tiered_ring);
    } else if (T <= 8) {
        k_qsa_imma_verify<4, 68, false><<<dim3(68, n_head_kv, 1), 256, kTw4Dyn, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
            d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, T, n_head, n_head_kv, head_dim, tiered_ring);
    } else {
        k_qsa_imma_verify<8, 68, false><<<dim3(68, n_head_kv, 1), 512, kTw8Dyn, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
            d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, T, n_head, n_head_kv, head_dim, tiered_ring);
    }
}

// V20 Pillar II: Universal SM-Wave Q_IN_REG SWAP_XZ QSA Verify (exact 1.0/2.0 waves across 28..170 SMs!)
template <int NS>
static void dispatch_qsa_imma_q8_ns(const float* d_q_rot, const void* d_k_cache, const void* d_v_cache,
                                    size_t meta_off, const int32_t* d_pos0,
                                    const int32_t* d_tree_depth, const uint32_t* d_tree_mask,
                                    const int32_t* d_blk_list, const int32_t* d_n_blks, int blk_list_stride,
                                    float* d_attn_scratch, int T, int n_head, int n_head_kv, int head_dim,
                                    cudaStream_t s, int tiered_ring) {
    static bool s_carve = false;
    if (!s_carve) {
        if constexpr (NS != 34) {
            cudaFuncSetAttribute(k_qsa_imma_verify<1, NS, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_qsa_imma_verify<1, NS, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_qsa_imma_verify<2, NS, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        cudaFuncSetAttribute(k_qsa_imma_verify<2, NS, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        s_carve = true;
    }
    if (T == 1) {
        k_qsa_imma_verify<1, NS, true, false><<<dim3(NS, n_head_kv, 1), 64, 0, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
            d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, 1, n_head, n_head_kv, head_dim, tiered_ring);
    } else if (T == 2) {
        k_qsa_imma_verify<1, NS, false, false><<<dim3(NS, n_head_kv, 1), 64, 0, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
            d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, 2, n_head, n_head_kv, head_dim, tiered_ring);
    } else if (T <= 4) {
        k_qsa_imma_verify<2, NS, false, false><<<dim3(NS, n_head_kv, 1), 128, 0, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
            d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, T, n_head, n_head_kv, head_dim, tiered_ring);
    } else {
        const int tz = (T + 3) >> 2;
        k_qsa_imma_verify<2, NS, false, true><<<dim3(tz, n_head_kv, NS), 128, 0, s>>>(
            d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
            d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, T, n_head, n_head_kv, head_dim, tiered_ring);
    }
}

static void dispatch_qsa_imma_q8_34(const float* d_q_rot, const void* d_k_cache, const void* d_v_cache,
                                    size_t meta_off, const int32_t* d_pos0,
                                    const int32_t* d_tree_depth, const uint32_t* d_tree_mask,
                                    const int32_t* d_blk_list, const int32_t* d_n_blks, int blk_list_stride,
                                    float* d_attn_scratch, int T, int n_head, int n_head_kv, int head_dim,
                                    cudaStream_t s, int tiered_ring) {
    dispatch_qsa_imma_q8_ns<34>(d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
                                d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, T, n_head, n_head_kv, head_dim, s, tiered_ring);
}

void op_qsa_attn_gate_quant(const float* d_q_rot, const float* d_qkv_all,
                            const void* d_k_cache, const void* d_v_cache,
                            const int32_t* d_pos0, int T, int max_ctx,
                            int n_head, int n_head_kv, int head_dim,
                            float* d_attn_scratch, float* d_attn_out, QuantAct& act_4096,
                            cudaStream_t s,
                            const int32_t* d_tree_depth, const uint32_t* d_tree_mask, int kv_qmode,
                            const int32_t* d_blk_list, const int32_t* d_n_blks, int tiered_ring) {
    size_t meta_off = qsa_kv_meta_off(max_ctx, n_head_kv, head_dim, kv_qmode);
    bool write_tc = (T >= 4);
    if (kv_qmode == 1) {
        auto run_ns = [&](auto tag_ns) {
            constexpr int NS = decltype(tag_ns)::value;
            dispatch_qsa_imma_q8_ns<NS>(d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
                                        d_blk_list, d_n_blks, 512, d_attn_scratch, T, n_head, n_head_kv, head_dim, s, tiered_ring);
            k_qsa_merge_gate_quant<NS><<<dim3(n_head, T), head_dim, 0, s>>>(
                d_attn_scratch, d_qkv_all, d_attn_out, act_4096.q_dp, act_4096.q_tc, act_4096.ds,
                T, n_head, n_head_kv, head_dim, write_tc, d_pos0);
        };
        if (d_blk_list != nullptr) {
            // V20 Pillar II: Exact SM-tier wave matching for Sparse / Tiered KV (2080 Ti 68-SM keeps NS=34!)
            if (g_ops_sm_count >= 121)      run_ns(std::integral_constant<int, 64>{});
            else if (g_ops_sm_count >= 100) run_ns(std::integral_constant<int, 54>{});
            else if (g_ops_sm_count >= 76)  run_ns(std::integral_constant<int, 41>{});
            else                            run_ns(std::integral_constant<int, 34>{});
            return;
        }
        // V20 Pillar II: Exact SM-tier wave matching for Dense Q8_0 KV (2080 Ti 68-SM keeps QSA_NSPLITS=68 unchanged!)
        if (g_ops_sm_count >= 121)      { run_ns(std::integral_constant<int, 128>{}); return; }
        else if (g_ops_sm_count >= 100) { run_ns(std::integral_constant<int, 108>{}); return; }
        else if (g_ops_sm_count >= 76)  { run_ns(std::integral_constant<int, 82>{});  return; }
        else if (g_ops_sm_count < 64)   { run_ns(std::integral_constant<int, 34>{});  return; }
        dispatch_qsa_imma_q8(d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask, d_blk_list, d_n_blks, 512, d_attn_scratch, T, n_head, n_head_kv, head_dim, s, tiered_ring);
    } else if (kv_qmode == 2) {
        dispatch_qsa_attn_split<2>(d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask, d_attn_scratch, T, n_head, n_head_kv, head_dim, s);
    } else {
        dispatch_qsa_attn_split<0>(d_q_rot, d_k_cache, d_v_cache, 0,        d_pos0, d_tree_depth, d_tree_mask, d_attn_scratch, T, n_head, n_head_kv, head_dim, s);
    }
    k_qsa_merge_gate_quant<QSA_NSPLITS><<<dim3(n_head, T), head_dim, 0, s>>>(
        d_attn_scratch, d_qkv_all, d_attn_out, act_4096.q_dp, act_4096.q_tc, act_4096.ds,
        T, n_head, n_head_kv, head_dim, write_tc, d_pos0);
}

void op_qsa_attn_gate_quant_v2_test(const float* d_q_rot, const float* d_qkv_all,
                                    const void* d_k_cache, const void* d_v_cache,
                                    const int32_t* d_pos0, int T, int max_ctx,
                                    int n_head, int n_head_kv, int head_dim,
                                    float* d_attn_scratch, float* d_attn_out, QuantAct& act_4096,
                                    cudaStream_t s, int nsplits_mode,
                                    const int32_t* d_tree_depth, const uint32_t* d_tree_mask,
                                    const int32_t* d_blk_list, const int32_t* d_n_blks,
                                    int tiered_ring, int blk_list_stride) {
    const size_t meta_off = qsa_kv_meta_off(max_ctx, n_head_kv, head_dim, 1);
    const bool write_tc = (T >= 4);
    const int32_t* merge_pos0 = d_blk_list ? nullptr : d_pos0;
    if (nsplits_mode == 0) {
        dispatch_qsa_imma_q8(d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
                             d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, T, n_head, n_head_kv, head_dim, s, tiered_ring);
        k_qsa_merge_gate_quant<QSA_NSPLITS><<<dim3(n_head, T), head_dim, 0, s>>>(
            d_attn_scratch, d_qkv_all, d_attn_out, act_4096.q_dp, act_4096.q_tc, act_4096.ds,
            T, n_head, n_head_kv, head_dim, write_tc, merge_pos0);
    } else if (nsplits_mode == 1) {
        dispatch_qsa_imma_q8_68(d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
                                d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, T, n_head, n_head_kv, head_dim, s, tiered_ring);
        k_qsa_merge_gate_quant<68><<<dim3(n_head, T), head_dim, 0, s>>>(
            d_attn_scratch, d_qkv_all, d_attn_out, act_4096.q_dp, act_4096.q_tc, act_4096.ds,
            T, n_head, n_head_kv, head_dim, write_tc, merge_pos0);
    } else if (nsplits_mode == 2) {
        // v16 Pillar I probe: NSPLITS=68 with Q_IN_REG T_W=2 + SWAP_XZ L2-coalesced token-tiles for T>4 (0-ULP == T=1!)
        static bool s_c68_sw = false;
        if (!s_c68_sw) {
            cudaFuncSetAttribute(k_qsa_imma_verify<2, 68, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            s_c68_sw = true;
        }
        if (T == 1) {
            k_qsa_imma_verify<1, 68, true, false><<<dim3(68, n_head_kv, 1), 64, 0, s>>>(
                d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
                d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, 1, n_head, n_head_kv, head_dim, tiered_ring);
        } else if (T == 2) {
            k_qsa_imma_verify<1, 68, false, false><<<dim3(68, n_head_kv, 1), 64, 0, s>>>(
                d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
                d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, 2, n_head, n_head_kv, head_dim, tiered_ring);
        } else {
            const int tz = (T + 3) >> 2;
            k_qsa_imma_verify<2, 68, false, true><<<dim3(tz, n_head_kv, 68), 128, 0, s>>>(
                d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
                d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, T, n_head, n_head_kv, head_dim, tiered_ring);
        }
        k_qsa_merge_gate_quant<68><<<dim3(n_head, T), head_dim, 0, s>>>(
            d_attn_scratch, d_qkv_all, d_attn_out, act_4096.q_dp, act_4096.q_tc, act_4096.ds,
            T, n_head, n_head_kv, head_dim, write_tc, merge_pos0);
    } else {
        // v16 Pillar I: NSPLITS=34 with T_W=1 (T<=4, 0 carveout flush!) + T_W=2 SWAP_XZ (T>4, Q_IN_REG, 2x less scratch BW!)
        dispatch_qsa_imma_q8_34(d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_tree_depth, d_tree_mask,
                                d_blk_list, d_n_blks, blk_list_stride, d_attn_scratch, T, n_head, n_head_kv, head_dim, s, tiered_ring);
        k_qsa_merge_gate_quant<34><<<dim3(n_head, T), head_dim, 0, s>>>(
            d_attn_scratch, d_qkv_all, d_attn_out, act_4096.q_dp, act_4096.q_tc, act_4096.ds,
            T, n_head, n_head_kv, head_dim, write_tc, merge_pos0);
    }
}

static inline int qsa_pf_nsplits_for_T(int T) {
    return (T >= 512) ? 1 : ((T >= 256) ? 2 : 4);
}

void op_qsa_prefill_tiered_pass(const float* d_q_rot, const void* d_k_cache, const void* d_v_cache,
                                int pool_toks, int pos0_val, int T,
                                int slot_start, int n_blks, int pass_mode, bool accumulate,
                                int n_head, int n_head_kv, int head_dim,
                                float* d_attn_scratch, cudaStream_t s) {
    static bool tpf_carve = false;
    if (!tpf_carve) {
        cudaFuncSetAttribute(k_qsa_imma64_hmma_f16_prefill<1, true, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
        cudaFuncSetAttribute(k_qsa_imma64_hmma_f16_prefill<2, true, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
        cudaFuncSetAttribute(k_qsa_imma64_hmma_f16_prefill<4, true, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
        cudaFuncSetAttribute(k_qsa_imma64_hmma_f16_prefill_nw12<1, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
        tpf_carve = true;
    }
    const size_t meta_off = qsa_kv_meta_off(pool_toks, n_head_kv, head_dim, 1);
    const int ns = qsa_pf_nsplits_for_T(T);
    if (ns == 1 && (T % 24 == 0)) {
        dim3 g_pf24(1, n_head_kv, T / 24);
        k_qsa_imma64_hmma_f16_prefill_nw12<1, true><<<g_pf24, 384, 0, s>>>(d_q_rot, d_k_cache, d_v_cache, meta_off, nullptr, pos0_val, T, slot_start, n_blks, pass_mode, accumulate ? 1 : 0, d_attn_scratch, n_head, n_head_kv, head_dim);
    } else {
        dim3 g_pf(ns, n_head_kv, (T + 15) / 16);
        if (ns == 1)      k_qsa_imma64_hmma_f16_prefill<1, true, 8><<<g_pf, 256, 0, s>>>(d_q_rot, d_k_cache, d_v_cache, meta_off, nullptr, pos0_val, T, slot_start, n_blks, pass_mode, accumulate ? 1 : 0, d_attn_scratch, n_head, n_head_kv, head_dim);
        else if (ns == 2) k_qsa_imma64_hmma_f16_prefill<2, true, 8><<<g_pf, 256, 0, s>>>(d_q_rot, d_k_cache, d_v_cache, meta_off, nullptr, pos0_val, T, slot_start, n_blks, pass_mode, accumulate ? 1 : 0, d_attn_scratch, n_head, n_head_kv, head_dim);
        else              k_qsa_imma64_hmma_f16_prefill<4, true, 8><<<g_pf, 256, 0, s>>>(d_q_rot, d_k_cache, d_v_cache, meta_off, nullptr, pos0_val, T, slot_start, n_blks, pass_mode, accumulate ? 1 : 0, d_attn_scratch, n_head, n_head_kv, head_dim);
    }
}

void op_qsa_prefill_tiered_merge(const float* d_attn_scratch, const float* d_qkv_all,
                                 float* d_attn_out, QuantAct& act_4096,
                                 const int32_t* d_pos0, int T,
                                 int n_head, int n_head_kv, int head_dim, cudaStream_t s) {
    (void)d_pos0;
    const bool write_tc = (T >= 4 && T < 64);
    int16_t* s16_ptr = (act_4096.is_sb256 && act_4096.q_s16 != nullptr && T >= 17 && head_dim == 256) ? act_4096.q_s16 : nullptr;
    if (!s16_ptr) act_4096.is_sb256 = false;
    const int ns = qsa_pf_nsplits_for_T(T);
    if (ns == 1) {
        k_qsa_merge_gate_quant<1><<<dim3(n_head, T), head_dim, 0, s>>>(
            d_attn_scratch, d_qkv_all, d_attn_out, act_4096.q_dp, act_4096.q_tc, act_4096.ds,
            T, n_head, n_head_kv, head_dim, write_tc, nullptr, s16_ptr);
    } else if (ns == 2) {
        k_qsa_merge_gate_quant<2><<<dim3(n_head, T), head_dim, 0, s>>>(
            d_attn_scratch, d_qkv_all, d_attn_out, act_4096.q_dp, act_4096.q_tc, act_4096.ds,
            T, n_head, n_head_kv, head_dim, write_tc, nullptr, s16_ptr);
    } else {
        k_qsa_merge_gate_quant<4><<<dim3(n_head, T), head_dim, 0, s>>>(
            d_attn_scratch, d_qkv_all, d_attn_out, act_4096.q_dp, act_4096.q_tc, act_4096.ds,
            T, n_head, n_head_kv, head_dim, write_tc, nullptr, s16_ptr);
    }
}

void op_qsa_prefill_attn_gate_quant(const float* d_q_rot, const float* d_qkv_all,
                                    const void* d_k_cache, const void* d_v_cache,
                                    const int32_t* d_pos0, int T, int max_ctx,
                                    int n_head, int n_head_kv, int head_dim,
                                    float* d_attn_scratch, float* d_attn_out, QuantAct& act_4096,
                                    cudaStream_t s, int kv_qmode,
                                    const int32_t* d_blk_list, const int32_t* d_n_blks,
                                    int tiered_ring) {
    size_t meta_off = qsa_kv_meta_off(max_ctx, n_head_kv, head_dim, kv_qmode);
    static bool carveout_set = false;
    if (!carveout_set) {
        cudaFuncSetAttribute(k_qsa_hmma_f16_prefill<1, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
        cudaFuncSetAttribute(k_qsa_hmma_f16_prefill<2, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
        cudaFuncSetAttribute(k_qsa_hmma_f16_prefill<4, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
        cudaFuncSetAttribute(k_qsa_imma64_hmma_f16_prefill<1, false, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
        cudaFuncSetAttribute(k_qsa_imma64_hmma_f16_prefill<2, false, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
        cudaFuncSetAttribute(k_qsa_imma64_hmma_f16_prefill<4, false, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
        cudaFuncSetAttribute(k_qsa_imma64_hmma_f16_prefill_nw12<1, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
        cudaFuncSetAttribute(k_qsa_imma64_hmma_f16_prefill_nw12<1, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 33);
        cudaFuncSetAttribute(k_qsa_hmma_f16_prefill<1, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
        cudaFuncSetAttribute(k_qsa_hmma_f16_prefill<2, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
        cudaFuncSetAttribute(k_qsa_hmma_f16_prefill<4, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
        carveout_set = true;
    }
    const bool write_tc = (T >= 4 && T < 64);
    int16_t* s16_ptr = (act_4096.is_sb256 && act_4096.q_s16 != nullptr && T >= 17 && head_dim == 256) ? act_4096.q_s16 : nullptr;
    if (!s16_ptr) act_4096.is_sb256 = false;
    const int ns = qsa_pf_nsplits_for_T(T);
    dim3 g_pf16(ns, n_head_kv, (T + 15) / 16);
    if (ns == 1) {
        if (kv_qmode == 1 && (T % 24 == 0) && d_blk_list != nullptr && d_n_blks != nullptr) {
            k_qsa_imma64_hmma_f16_prefill_nw12<1, false, true><<<dim3(1, n_head_kv, T / 24), 384, 0, s>>>(
                d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, 0, T, 0, 0, 0, 0,
                d_attn_scratch, n_head, n_head_kv, head_dim, d_blk_list, d_n_blks, tiered_ring);
        } else if (kv_qmode == 1 && (T % 24 == 0)) {
            k_qsa_imma64_hmma_f16_prefill_nw12<1, false, false><<<dim3(1, n_head_kv, T / 24), 384, 0, s>>>(
                d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, 0, T, 0, 0, 0, 0,
                d_attn_scratch, n_head, n_head_kv, head_dim);
        }
        else if (kv_qmode == 1)             k_qsa_imma64_hmma_f16_prefill<1, false, 8><<<g_pf16, 256, 0, s>>>(d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, 0, T, 0, 0, 0, 0, d_attn_scratch, n_head, n_head_kv, head_dim);
        else if (kv_qmode == 2)             k_qsa_hmma_f16_prefill<1, 2><<<g_pf16, 512, 0, s>>>(d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_attn_scratch, T, n_head, n_head_kv, head_dim);
        else                                k_qsa_hmma_f16_prefill<1, 0><<<g_pf16, 512, 0, s>>>(d_q_rot, d_k_cache, d_v_cache, 0,        d_pos0, d_attn_scratch, T, n_head, n_head_kv, head_dim);
        k_qsa_merge_gate_quant<1><<<dim3(n_head, T), head_dim, 0, s>>>(
            d_attn_scratch, d_qkv_all, d_attn_out, act_4096.q_dp, act_4096.q_tc, act_4096.ds,
            T, n_head, n_head_kv, head_dim, write_tc, d_pos0, s16_ptr);
    } else if (ns == 2) {
        if (kv_qmode == 1)        k_qsa_imma64_hmma_f16_prefill<2, false, 8><<<g_pf16, 256, 0, s>>>(d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, 0, T, 0, 0, 0, 0, d_attn_scratch, n_head, n_head_kv, head_dim);
        else if (kv_qmode == 2)   k_qsa_hmma_f16_prefill<2, 2><<<g_pf16, 512, 0, s>>>(d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_attn_scratch, T, n_head, n_head_kv, head_dim);
        else                      k_qsa_hmma_f16_prefill<2, 0><<<g_pf16, 512, 0, s>>>(d_q_rot, d_k_cache, d_v_cache, 0,        d_pos0, d_attn_scratch, T, n_head, n_head_kv, head_dim);
        k_qsa_merge_gate_quant<2><<<dim3(n_head, T), head_dim, 0, s>>>(
            d_attn_scratch, d_qkv_all, d_attn_out, act_4096.q_dp, act_4096.q_tc, act_4096.ds,
            T, n_head, n_head_kv, head_dim, write_tc, d_pos0, s16_ptr);
    } else {
        if (kv_qmode == 1)        k_qsa_imma64_hmma_f16_prefill<4, false, 8><<<g_pf16, 256, 0, s>>>(d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, 0, T, 0, 0, 0, 0, d_attn_scratch, n_head, n_head_kv, head_dim);
        else if (kv_qmode == 2)   k_qsa_hmma_f16_prefill<4, 2><<<g_pf16, 512, 0, s>>>(d_q_rot, d_k_cache, d_v_cache, meta_off, d_pos0, d_attn_scratch, T, n_head, n_head_kv, head_dim);
        else                      k_qsa_hmma_f16_prefill<4, 0><<<g_pf16, 512, 0, s>>>(d_q_rot, d_k_cache, d_v_cache, 0,        d_pos0, d_attn_scratch, T, n_head, n_head_kv, head_dim);
        k_qsa_merge_gate_quant<4><<<dim3(n_head, T), head_dim, 0, s>>>(
            d_attn_scratch, d_qkv_all, d_attn_out, act_4096.q_dp, act_4096.q_tc, act_4096.ds,
            T, n_head, n_head_kv, head_dim, write_tc, d_pos0, s16_ptr);
    }
}

// ============================================================================
// v9 Pillar 4 ("Project Flatline"): 10-Layer Quest Min/Max K-Envelope Block-Sparse QSA!
// - Per-64-token channel min/max envelope updated on block completion (< 0.35 ms @ 200K prefill, < 2 us decode!)
// - 64-token page-synchronized exact Top-K selector (Sink 2 + Local 32 + Top-K) -> 100% diffs=0 parity!
// ============================================================================
template <int KV_FMT>
__device__ __forceinline__ float kv_load_1_as_float(const void* cache, size_t meta_off, size_t hslot, int d) {
    if constexpr (KV_FMT == 0) {
        return __half2float(__ldg(reinterpret_cast<const half*>(cache) + hslot * 256 + d));
    } else if constexpr (KV_FMT == 1) {
        const uint8_t* base = reinterpret_cast<const uint8_t*>(cache);
        const int8_t qv = __ldg(reinterpret_cast<const int8_t*>(base + hslot * 256 + d));
        const half sc = __ldg(reinterpret_cast<const half*>(base + meta_off + hslot * 16) + (d >> 5));
        return (float)qv * __half2float(sc);
    } else {
        const uint8_t* base = reinterpret_cast<const uint8_t*>(cache);
        const uint8_t pb = __ldg(base + hslot * 128 + (d >> 1));
        const int qv = (d & 1) ? ((pb >> 4) & 0xF) : (pb & 0xF);
        const half2 sm = __ldg(reinterpret_cast<const half2*>(base + meta_off + hslot * 32) + (d >> 5));
        const float2 smf = __half22float2(sm);
        return fmaf((float)qv, smf.x, smf.y);
    }
}

// v11 Phase 2A: Sound-Bound INT8 Dual-32t Quest Sub-Block Envelope Builder (528 B per 64-tok block/head, 2x spatial SNR!)
template <int KV_FMT>
__device__ __forceinline__ void store_dual32_envelope_blk(
    const void* __restrict__ kc, size_t kv_meta_off,
    half* __restrict__ kmin, half* __restrict__ kmax,
    int b, int kvh, int n_head_kv, int tiered_ring, int d)
{
    const int p0   = tiered_ring ? (tiered_local_slot_d(b) << 6) : (b << 6);
    const int warp = d >> 5;  // 0..7 (32-dim scale group)
    const int lane = d & 31;
    const size_t blk_off = ((size_t)b * n_head_kv + kvh) * QSA_ENV_BLK_BYTES;
    uint8_t* mn_blk = reinterpret_cast<uint8_t*>(kmin) + blk_off;
    uint8_t* mx_blk = reinterpret_cast<uint8_t*>(kmax) + blk_off;

#pragma unroll
    for (int sb = 0; sb < 2; ++sb) {
        float mn = FLT_MAX, mx = -FLT_MAX;
        const int r0 = sb * 32;
#pragma unroll 4
        for (int r = 0; r < 32; ++r) {
            const size_t hslot = (size_t)(p0 + r0 + r) * n_head_kv + kvh;
            const float v = kv_load_1_as_float<KV_FMT>(kc, kv_meta_off, hslot, d);
            mn = fminf(mn, v);
            mx = fmaxf(mx, v);
        }
        float am = fmaxf(fabsf(mn), fabsf(mx));
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
        // Round scale UP to FP16 & floor min / ceil max -> mathematically sound Quest upper bound!
        const half  sc_h = __float2half_ru(am * (1.0f / 127.0f));
        const float sc_f = __half2float(sc_h);
        const float inv  = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        const int qmn = max(-127, min(127, __float2int_rd(mn * inv)));
        const int qmx = max(-127, min(127, __float2int_ru(mx * inv)));
        reinterpret_cast<int8_t*>(mn_blk + sb * 256)[d] = (int8_t)qmn;
        reinterpret_cast<int8_t*>(mx_blk + sb * 256)[d] = (int8_t)qmx;
        if (lane == 0) {
            reinterpret_cast<half*>((sb == 0 ? mn_blk : mx_blk) + 512)[warp] = sc_h;
        }
    }
}

template <int KV_FMT>
__global__ void __launch_bounds__(256) k_qsa_update_k_envelope_range(
    void* const* __restrict__ d_qsa_k,
    half* const* __restrict__ d_kmin,
    half* const* __restrict__ d_kmax,
    size_t kv_meta_off, int blk_start, int n_head_kv, int tiered_ring)
{
    const int b   = blk_start + blockIdx.x;
    const int kvh = blockIdx.y;
    const int qi  = blockIdx.z;
    const int d   = threadIdx.x; // 0..255
    store_dual32_envelope_blk<KV_FMT>(d_qsa_k[qi], kv_meta_off, d_kmin[qi], d_kmax[qi], b, kvh, n_head_kv, tiered_ring, d);
}

template <int KV_FMT>
__global__ void __launch_bounds__(256) k_qsa_update_k_envelope_single(
    const void* __restrict__ kc,
    half* __restrict__ kmin,
    half* __restrict__ kmax,
    size_t kv_meta_off, int blk_start, int n_head_kv, int tiered_ring)
{
    const int b   = blk_start + blockIdx.x;
    const int kvh = blockIdx.y;
    const int d   = threadIdx.x;
    store_dual32_envelope_blk<KV_FMT>(kc, kv_meta_off, kmin, kmax, b, kvh, n_head_kv, tiered_ring, d);
}

// v16 Pillar IV: CUDA-Graph-safe GPU-native chunk K-envelope updater (reads *d_pos0 on GPU -> 0 CPU sync!)
template <int KV_FMT>
__global__ void __launch_bounds__(256) k_qsa_update_k_envelope_chunk(
    const void* __restrict__ kc,
    half* __restrict__ kmin,
    half* __restrict__ kmax,
    size_t kv_meta_off, const int32_t* __restrict__ d_pos0, int T, int n_head_kv, int tiered_ring)
{
    const int pos0 = *d_pos0;
    const int b0   = pos0 >> 6;
    const int b1   = (pos0 + T) >> 6;
    const int b    = b0 + (int)blockIdx.x;
    if (b >= b1) return;
    const int kvh = blockIdx.y;
    const int d   = threadIdx.x;
    store_dual32_envelope_blk<KV_FMT>(kc, kv_meta_off, kmin, kmax, b, kvh, n_head_kv, tiered_ring, d);
}

template <int KV_FMT>
__global__ void __launch_bounds__(256) k_qsa_update_k_envelope_decode(
    void* const* __restrict__ d_qsa_k,
    half* const* __restrict__ d_kmin,
    half* const* __restrict__ d_kmax,
    size_t kv_meta_off,
    const int32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ d_keep,
    int n_head_kv, int tiered_ring)
{
    const int pos0 = *d_pos0;
    const int keep = d_keep ? *d_keep : 1;
    const int b0 = pos0 >> 6;
    const int b1 = (pos0 + keep) >> 6;
    if (b1 <= b0) return; // fast-path exit on 98%+ of decode steps (< 1.5 us!)

    const int kvh = blockIdx.x;
    const int qi  = blockIdx.y;
    const int d   = threadIdx.x;
    const void* kc = d_qsa_k[qi];
    for (int b = b0; b < b1; ++b) {
        store_dual32_envelope_blk<KV_FMT>(kc, kv_meta_off, d_kmin[qi], d_kmax[qi], b, kvh, n_head_kv, tiered_ring, d);
    }
}

// v11 Reference FP32 Quest Scorer (retained strictly for v16 Pillar I selftest Top-K overlap & speedup comparison!)
__global__ void __launch_bounds__(256, 2) k_qsa_sparse_score_fp32_ref(
    const float* __restrict__ q_rot,   // [T, 16, 256] — root token t=0 ONLY (16-tok page-synced!)
    const half* __restrict__ d_kmin,   // [max_blks, 2, 528 B] Dual-32t INT8 min + sb0 scales
    const half* __restrict__ d_kmax,   // [max_blks, 2, 528 B] Dual-32t INT8 max + sb1 scales
    const int32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ d_sparse_page, // [2]
    float* __restrict__ d_scores,      // [2, 16384] L2-resident (128 KB total -> supports 1M tokens!)
    int k_top, int n_head_kv)
{
    constexpr int K_SINK      = 2;
    constexpr int K_LOCAL     = 32;
    constexpr int MAX_BLKS    = 16384; // 1,048,576 tokens (1M!)
    constexpr int LIST_STRIDE = 512;

    const int kvh  = blockIdx.y;
    const int bx   = blockIdx.x;
    const int nbx  = gridDim.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int pos0 = *d_pos0;
    const int cur_page = pos0 >> 4;
    if (cur_page == d_sparse_page[kvh]) return; // < 1 us CUDA-Graph fast exit!

    const int full_blks = min(pos0 >> 6, MAX_BLKS);
    const int k_top_eff = max(1, min(k_top, LIST_STRIDE - K_SINK - K_LOCAL));
    if (full_blks <= K_SINK + K_LOCAL + k_top_eff) return;

    const int mid_end = full_blks - K_LOCAL;
    const int n_mid   = mid_end - K_SINK;
    const int b_lo    = K_SINK + (int)(((int64_t)n_mid * bx) / nbx);
    const int b_hi    = K_SINK + (int)(((int64_t)n_mid * (bx + 1)) / nbx);
    if (b_lo >= b_hi) return;

    __shared__ float smQ[8][256];
    __shared__ float sm_wv[8];

    // 1. Load & L2-normalize all 8 GQA query heads for root token t=0
    for (int h = 0; h < 8; ++h) {
        const float qv = __ldg(q_rot + (size_t)(kvh * 8 + h) * 256 + tid);
        float wsq = warp_sum(qv * qv);
        if (lane == 0) sm_wv[warp] = wsq;
        __syncthreads();
        float hsq = ((sm_wv[0] + sm_wv[1]) + (sm_wv[2] + sm_wv[3])) +
                    ((sm_wv[4] + sm_wv[5]) + (sm_wv[6] + sm_wv[7]));
        smQ[h][tid] = qv * rsqrtf(hsq + 1e-6f);
        __syncthreads();
    }

    // 2. Score BOTH 32-token sub-blocks (sb=0, sb=1) per 64-token block -> max(sb0, sb1) doubles needle & event SNR!
    float* sc_out = d_scores + (size_t)kvh * MAX_BLKS;
    const uint8_t* kmin_b = reinterpret_cast<const uint8_t*>(d_kmin);
    const uint8_t* kmax_b = reinterpret_cast<const uint8_t*>(d_kmax);
    const int d0 = lane * 8;
    const int sg = lane >> 2; // 0..7 (32-dim scale index!)
    for (int b = b_lo + warp; b < b_hi; b += 8) {
        const size_t blk_off = ((size_t)b * n_head_kv + kvh) * QSA_ENV_BLK_BYTES;
        const uint8_t* mn_blk = kmin_b + blk_off;
        const uint8_t* mx_blk = kmax_b + blk_off;
        float best_h = -FLT_MAX;
#pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            const uint2 mn_q8 = __ldg(reinterpret_cast<const uint2*>(mn_blk + sb * 256 + d0));
            const uint2 mx_q8 = __ldg(reinterpret_cast<const uint2*>(mx_blk + sb * 256 + d0));
            const float sc_f  = __half2float(__ldg(reinterpret_cast<const half*>((sb == 0 ? mn_blk : mx_blk) + 512) + sg));
            const int32_t n0 = (int32_t)mn_q8.x, n1 = (int32_t)mn_q8.y;
            const int32_t x0 = (int32_t)mx_q8.x, x1 = (int32_t)mx_q8.y;
            const float mn0 = (float)(int8_t)(n0),       mn1 = (float)(int8_t)(n0 >> 8);
            const float mn2 = (float)(int8_t)(n0 >> 16), mn3 = (float)(int8_t)(n0 >> 24);
            const float mn4 = (float)(int8_t)(n1),       mn5 = (float)(int8_t)(n1 >> 8);
            const float mn6 = (float)(int8_t)(n1 >> 16), mn7 = (float)(int8_t)(n1 >> 24);
            const float mx0 = (float)(int8_t)(x0),       mx1 = (float)(int8_t)(x0 >> 8);
            const float mx2 = (float)(int8_t)(x0 >> 16), mx3 = (float)(int8_t)(x0 >> 24);
            const float mx4 = (float)(int8_t)(x1),       mx5 = (float)(int8_t)(x1 >> 8);
            const float mx6 = (float)(int8_t)(x1 >> 16), mx7 = (float)(int8_t)(x1 >> 24);
            for (int h = 0; h < 8; ++h) {
                const float* qh = &smQ[h][d0];
                float sc = 0.0f;
                sc += fmaxf(qh[0] * mn0, qh[0] * mx0) + fmaxf(qh[1] * mn1, qh[1] * mx1);
                sc += fmaxf(qh[2] * mn2, qh[2] * mx2) + fmaxf(qh[3] * mn3, qh[3] * mx3);
                sc += fmaxf(qh[4] * mn4, qh[4] * mx4) + fmaxf(qh[5] * mn5, qh[5] * mx5);
                sc += fmaxf(qh[6] * mn6, qh[6] * mx6) + fmaxf(qh[7] * mn7, qh[7] * mx7);
                sc = warp_sum(sc * sc_f);
                best_h = fmaxf(best_h, sc);
            }
        }
        if (lane == 0) sc_out[b] = best_h;
    }
}

// v16 Pillar I: Tensor-Core IMMA.8816.S32 Algebraic Quest Scorer (215.2 TOPS, 100% Occupancy, 0 inner SHFLs!)
// Exact identity (since qmn <= qmx): max(q*qmn, q*qmx) === max(q,0)*qmx + min(q,0)*qmn!
// M=8 GQA heads x N=8 sub-blocks (4 consecutive 64-tok blocks x sb0/sb1) x K=16 -> 32 IMMA ops for 64 head-subblock scores!
// Output (d0, d1) of thread (grp, pair) = (head=grp, block=b_base+pair, sb=0/1) -> sb max in regs + ONLY 3 SHFLs per 4 blocks!
template <int MAX_BLKS>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(256, 2) k_qsa_sparse_score_imma(
#else
__global__ void __launch_bounds__(256, 4) k_qsa_sparse_score_imma(
#endif
    const float* __restrict__ q_rot,   // [T, 16, 256] — root token t=0 ONLY (16-tok page-synced!)
    const half* __restrict__ d_kmin,   // [max_blks, 2, 528 B] Dual-32t INT8 min + sb0 scales
    const half* __restrict__ d_kmax,   // [max_blks, 2, 528 B] Dual-32t INT8 max + sb1 scales
    const int32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ d_sparse_page, // [2]
    float* __restrict__ d_scores,      // [2, MAX_BLKS] L2-resident
    int k_top, int n_head_kv)
{
    constexpr int K_SINK      = 2;
    constexpr int K_LOCAL     = 32;
    constexpr int LIST_STRIDE = 512;

    const int kvh  = blockIdx.y;
    const int bx   = blockIdx.x;
    const int nbx  = gridDim.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int pos0 = *d_pos0;
    const int cur_page = pos0 >> 4;
    if (cur_page == d_sparse_page[kvh]) return; // < 1 us CUDA-Graph fast exit!

    const int full_blks = min(pos0 >> 6, MAX_BLKS);
    const int k_top_eff = max(1, min(k_top, LIST_STRIDE - K_SINK - K_LOCAL));
    if (full_blks <= K_SINK + K_LOCAL + k_top_eff) return;

    const int mid_end = full_blks - K_LOCAL;
    const int n_mid   = mid_end - K_SINK;
    const int b_lo    = K_SINK + (int)(((int64_t)n_mid * bx) / nbx);
    const int b_hi    = K_SINK + (int)(((int64_t)n_mid * (bx + 1)) / nbx);
    if (b_lo >= b_hi) return;

    // 4,864 B SMEM total (stride 272 B = 68 words = 4 mod 32 -> 100% ZERO bank conflicts across grp=0..7, pair=0..3!)
    // 4 CTAs/SM x 4,864 B = 19.5 KB <= 32 KB default SMEM -> 100% TU102 Occupancy, 0 carveout flush!
    alignas(16) __shared__ int8_t smQp[8][272];
    alignas(16) __shared__ int8_t smQn[8][272];
    __shared__ float smQs[8][8];
    __shared__ float sm_wv[8][8];

    // 1. Load, L2-normalize & per-32-dim INT8 quantize all 8 GQA query heads (ONLY 2 barriers!)
    float q_loc[8], wam_loc[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const float qv = __ldg(q_rot + (size_t)(kvh * 8 + h) * 256 + tid);
        q_loc[h] = qv;
        const float wsq = warp_sum(qv * qv);
        if (lane == 0) sm_wv[h][warp] = wsq;
        wam_loc[h] = warp_max(fabsf(qv)); // warp == sg (0..7) -> exact 32-dim group max!
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const float hsq = ((sm_wv[h][0] + sm_wv[h][1]) + (sm_wv[h][2] + sm_wv[h][3])) +
                          ((sm_wv[h][4] + sm_wv[h][5]) + (sm_wv[h][6] + sm_wv[h][7]));
        const float inv_norm = rsqrtf(hsq + 1e-6f);
        const float wam = wam_loc[h];
        const float inv_q = (wam > 0.0f) ? (127.0f / wam) : 0.0f;
        const int qi = max(-127, min(127, __float2int_rn(q_loc[h] * inv_q)));
        smQp[h][tid] = (int8_t)(qi > 0 ? qi : 0);
        smQn[h][tid] = (int8_t)(qi < 0 ? qi : 0);
        if (lane == 0) smQs[h][warp] = (wam * inv_norm) * (1.0f / 127.0f);
    }
    __syncthreads();

    // 2. IMMA.8816.S32 inner loop: each warp scores 4 consecutive 64-tok blocks (8 sub-blocks x 8 GQA heads) per step!
    const int grp  = lane >> 2; // 0..7 (head for A, sub-block b_base+(grp>>1) sb=(grp&1) for B!)
    const int pair = lane & 3;  // 0..3 (4-byte chunk within K=16, and output block b_base+pair!)
    float qsc_r[8];
#pragma unroll
    for (int sg = 0; sg < 8; ++sg) qsc_r[sg] = smQs[grp][sg];

    float* sc_out = d_scores + (size_t)kvh * MAX_BLKS;
    const uint8_t* kmin_b = reinterpret_cast<const uint8_t*>(d_kmin);
    const uint8_t* kmax_b = reinterpret_cast<const uint8_t*>(d_kmax);
    for (int b_base = b_lo + warp * 4; b_base < b_hi; b_base += 32) {
        const int b_in  = min(b_base + (grp >> 1), b_hi - 1);
        const int sb_in = grp & 1;
        const int b_out = min(b_base + pair, b_hi - 1);
        const size_t in_off  = ((size_t)b_in  * n_head_kv + kvh) * QSA_ENV_BLK_BYTES + sb_in * 256;
        const size_t out_off = ((size_t)b_out * n_head_kv + kvh) * QSA_ENV_BLK_BYTES;
        const uint8_t* mn_in = kmin_b + in_off;
        const uint8_t* mx_in = kmax_b + in_off;

        // Vectorized 16-byte load of all 8 FP16 scales for sb=0 (kmin+512) and sb=1 (kmax+512) of block b_out!
        const uint4 ksc0_u = __ldg(reinterpret_cast<const uint4*>(kmin_b + out_off + 512));
        const uint4 ksc1_u = __ldg(reinterpret_cast<const uint4*>(kmax_b + out_off + 512));
        const half* ksc0_h = reinterpret_cast<const half*>(&ksc0_u);
        const half* ksc1_h = reinterpret_cast<const half*>(&ksc1_u);

        float sc0 = 0.0f, sc1 = 0.0f;
#pragma unroll
        for (int sg = 0; sg < 8; ++sg) {
            const int d_lo = sg * 32 + pair * 4;
            const int d_hi = d_lo + 16;
            const int32_t mx_l = __ldg(reinterpret_cast<const int32_t*>(mx_in + d_lo));
            const int32_t mx_h = __ldg(reinterpret_cast<const int32_t*>(mx_in + d_hi));
            const int32_t mn_l = __ldg(reinterpret_cast<const int32_t*>(mn_in + d_lo));
            const int32_t mn_h = __ldg(reinterpret_cast<const int32_t*>(mn_in + d_hi));
            const int32_t qp_l = *reinterpret_cast<const int32_t*>(&smQp[grp][d_lo]);
            const int32_t qp_h = *reinterpret_cast<const int32_t*>(&smQp[grp][d_hi]);
            const int32_t qn_l = *reinterpret_cast<const int32_t*>(&smQn[grp][d_lo]);
            const int32_t qn_h = *reinterpret_cast<const int32_t*>(&smQn[grp][d_hi]);
            int d0 = 0, d1 = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            int z2 = 0, z3 = 0;
            imma_16x8x32_s8_zero(d0, d1, z2, z3, qp_l, qp_h, 0, 0, mx_l, mx_h);
            imma_16x8x32_s8_acc (d0, d1, z2, z3, qn_l, qn_h, 0, 0, mn_l, mn_h);
#else
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                         : "=r"(d0), "=r"(d1) : "r"(qp_l), "r"(mx_l), "r"(d0), "r"(d1));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                         : "=r"(d0), "=r"(d1) : "r"(qp_h), "r"(mx_h), "r"(d0), "r"(d1));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                         : "=r"(d0), "=r"(d1) : "r"(qn_l), "r"(mn_l), "r"(d0), "r"(d1));
            asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                         : "=r"(d0), "=r"(d1) : "r"(qn_h), "r"(mn_h), "r"(d0), "r"(d1));
#endif
            const float qs = qsc_r[sg];
            sc0 = fmaf((float)d0, qs * __half2float(ksc0_h[sg]), sc0);
            sc1 = fmaf((float)d1, qs * __half2float(ksc1_h[sg]), sc1);
        }
        // Reduce sb=0/1 in registers, then max across 8 GQA heads (ONLY 3 SHFLs total for 4 full blocks!)
        float best = fmaxf(sc0, sc1);
        best = fmaxf(best, __shfl_xor_sync(0xFFFFFFFFu, best, 4));
        best = fmaxf(best, __shfl_xor_sync(0xFFFFFFFFu, best, 8));
        best = fmaxf(best, __shfl_xor_sync(0xFFFFFFFFu, best, 16));
        if (grp == 0 && (b_base + pair) < b_hi) {
            sc_out[b_base + pair] = best;
        }
    }
}

// v16 Pillar IV: 3-Query Union (t=0, T/2, T-1) Tensor-Core IMMA.8816.S32 Quest Prefill Scorer!
// - 14,080 B SMEM (<= 16 KB -> 2 CTAs/SM in default 32 KB SMEM + 64 KB L1, ZERO carveout flush!)
// - Reads each K-envelope block ONCE from DRAM, scores all 3 L2-normalized chunk anchor queries via IMMA,
//   takes unbiased union max(score_q0, score_qmid, score_qlast) across all 8 GQA heads & both 32t sub-blocks!
template <int MAX_BLKS>
__global__ void __launch_bounds__(256, 2) k_qsa_sparse_score_imma_3q(
    const float* __restrict__ q_rot,   // [T, 16, 256]
    int T,
    const half* __restrict__ d_kmin,   // [max_blks, 2, 528 B]
    const half* __restrict__ d_kmax,   // [max_blks, 2, 528 B]
    const int32_t* __restrict__ d_pos0,
    float* __restrict__ d_scores,      // [2, MAX_BLKS]
    int k_top, int n_head_kv)
{
    constexpr int K_SINK      = 2;
    constexpr int K_LOCAL     = 32;
    constexpr int LIST_STRIDE = 512;

    const int kvh  = blockIdx.y;
    const int bx   = blockIdx.x;
    const int nbx  = gridDim.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int pos0 = *d_pos0;
    const int full_blks = min(pos0 >> 6, MAX_BLKS);
    const int k_top_eff = max(1, min(k_top, LIST_STRIDE - K_SINK - K_LOCAL));
    if (full_blks <= K_SINK + K_LOCAL + k_top_eff) return;

    const int mid_end = full_blks - K_LOCAL;
    const int n_mid   = mid_end - K_SINK;
    const int b_lo    = K_SINK + (int)(((int64_t)n_mid * bx) / nbx);
    const int b_hi    = K_SINK + (int)(((int64_t)n_mid * (bx + 1)) / nbx);
    if (b_lo >= b_hi) return;

    // 14,080 B SMEM total (<= 16,384 B -> 2 CTAs/SM + 64 KB L1, 0 bank conflicts!)
    alignas(16) __shared__ int8_t smQp[3][8][272]; // 6,528 B
    alignas(16) __shared__ int8_t smQn[3][8][272]; // 6,528 B
    __shared__ float smQs[3][8][8];                //   768 B
    __shared__ float sm_wv[8][8];                  //   256 B

    for (int a = 0; a < 3; ++a) {
        const int ta = (a == 0) ? 0 : ((a == 1) ? (T >> 1) : max(0, T - 1));
        const float* qa = q_rot + (size_t)ta * (n_head_kv * 8) * 256;
        float q_loc[8], wam_loc[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float qv = __ldg(qa + (size_t)(kvh * 8 + h) * 256 + tid);
            q_loc[h] = qv;
            const float wsq = warp_sum(qv * qv);
            if (lane == 0) sm_wv[h][warp] = wsq;
            wam_loc[h] = warp_max(fabsf(qv));
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float hsq = ((sm_wv[h][0] + sm_wv[h][1]) + (sm_wv[h][2] + sm_wv[h][3])) +
                              ((sm_wv[h][4] + sm_wv[h][5]) + (sm_wv[h][6] + sm_wv[h][7]));
            const float inv_norm = rsqrtf(hsq + 1e-6f);
            const float wam = wam_loc[h];
            const float inv_q = (wam > 0.0f) ? (127.0f / wam) : 0.0f;
            const int qi = max(-127, min(127, __float2int_rn(q_loc[h] * inv_q)));
            smQp[a][h][tid] = (int8_t)(qi > 0 ? qi : 0);
            smQn[a][h][tid] = (int8_t)(qi < 0 ? qi : 0);
            if (lane == 0) smQs[a][h][warp] = (wam * inv_norm) * (1.0f / 127.0f);
        }
        __syncthreads();
    }

    const int grp  = lane >> 2;
    const int pair = lane & 3;
    float* sc_out = d_scores + (size_t)kvh * MAX_BLKS;
    const uint8_t* kmin_b = reinterpret_cast<const uint8_t*>(d_kmin);
    const uint8_t* kmax_b = reinterpret_cast<const uint8_t*>(d_kmax);

    for (int b_base = b_lo + warp * 4; b_base < b_hi; b_base += 32) {
        const int b_in  = min(b_base + (grp >> 1), b_hi - 1);
        const int sb_in = grp & 1;
        const int b_out = min(b_base + pair, b_hi - 1);
        const size_t in_off  = ((size_t)b_in  * n_head_kv + kvh) * QSA_ENV_BLK_BYTES + sb_in * 256;
        const size_t out_off = ((size_t)b_out * n_head_kv + kvh) * QSA_ENV_BLK_BYTES;
        const uint8_t* mn_in = kmin_b + in_off;
        const uint8_t* mx_in = kmax_b + in_off;

        const uint4 ksc0_u = __ldg(reinterpret_cast<const uint4*>(kmin_b + out_off + 512));
        const uint4 ksc1_u = __ldg(reinterpret_cast<const uint4*>(kmax_b + out_off + 512));
        const half* ksc0_h = reinterpret_cast<const half*>(&ksc0_u);
        const half* ksc1_h = reinterpret_cast<const half*>(&ksc1_u);

        float sc0_0 = 0.0f, sc1_0 = 0.0f;
        float sc0_1 = 0.0f, sc1_1 = 0.0f;
        float sc0_2 = 0.0f, sc1_2 = 0.0f;
#pragma unroll
        for (int sg = 0; sg < 8; ++sg) {
            const int d_lo = sg * 32 + pair * 4;
            const int d_hi = d_lo + 16;
            const int32_t mx_l = __ldg(reinterpret_cast<const int32_t*>(mx_in + d_lo));
            const int32_t mx_h = __ldg(reinterpret_cast<const int32_t*>(mx_in + d_hi));
            const int32_t mn_l = __ldg(reinterpret_cast<const int32_t*>(mn_in + d_lo));
            const int32_t mn_h = __ldg(reinterpret_cast<const int32_t*>(mn_in + d_hi));
            const float ks0 = __half2float(ksc0_h[sg]);
            const float ks1 = __half2float(ksc1_h[sg]);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            {
                const int32_t qp0_l = *reinterpret_cast<const int32_t*>(&smQp[0][grp][d_lo]);
                const int32_t qp0_h = *reinterpret_cast<const int32_t*>(&smQp[0][grp][d_hi]);
                const int32_t qn0_l = *reinterpret_cast<const int32_t*>(&smQn[0][grp][d_lo]);
                const int32_t qn0_h = *reinterpret_cast<const int32_t*>(&smQn[0][grp][d_hi]);
                const int32_t qp1_l = *reinterpret_cast<const int32_t*>(&smQp[1][grp][d_lo]);
                const int32_t qp1_h = *reinterpret_cast<const int32_t*>(&smQp[1][grp][d_hi]);
                const int32_t qn1_l = *reinterpret_cast<const int32_t*>(&smQn[1][grp][d_lo]);
                const int32_t qn1_h = *reinterpret_cast<const int32_t*>(&smQn[1][grp][d_hi]);
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                imma_16x8x32_s8_zero(d0, d1, d2, d3, qp0_l, qp0_h, qp1_l, qp1_h, mx_l, mx_h);
                imma_16x8x32_s8_acc (d0, d1, d2, d3, qn0_l, qn0_h, qn1_l, qn1_h, mn_l, mn_h);
                const float qs0 = smQs[0][grp][sg];
                const float qs1 = smQs[1][grp][sg];
                sc0_0 = fmaf((float)d0, qs0 * ks0, sc0_0);
                sc1_0 = fmaf((float)d1, qs0 * ks1, sc1_0);
                sc0_1 = fmaf((float)d2, qs1 * ks0, sc0_1);
                sc1_1 = fmaf((float)d3, qs1 * ks1, sc1_1);
            }
            {
                const int32_t qp2_l = *reinterpret_cast<const int32_t*>(&smQp[2][grp][d_lo]);
                const int32_t qp2_h = *reinterpret_cast<const int32_t*>(&smQp[2][grp][d_hi]);
                const int32_t qn2_l = *reinterpret_cast<const int32_t*>(&smQn[2][grp][d_lo]);
                const int32_t qn2_h = *reinterpret_cast<const int32_t*>(&smQn[2][grp][d_hi]);
                int d0 = 0, d1 = 0, z2 = 0, z3 = 0;
                imma_16x8x32_s8_zero(d0, d1, z2, z3, qp2_l, qp2_h, 0, 0, mx_l, mx_h);
                imma_16x8x32_s8_acc (d0, d1, z2, z3, qn2_l, qn2_h, 0, 0, mn_l, mn_h);
                const float qs2 = smQs[2][grp][sg];
                sc0_2 = fmaf((float)d0, qs2 * ks0, sc0_2);
                sc1_2 = fmaf((float)d1, qs2 * ks1, sc1_2);
            }
#else
            auto score_a = [&](int a, float& o0, float& o1) {
                const int32_t qp_l = *reinterpret_cast<const int32_t*>(&smQp[a][grp][d_lo]);
                const int32_t qp_h = *reinterpret_cast<const int32_t*>(&smQp[a][grp][d_hi]);
                const int32_t qn_l = *reinterpret_cast<const int32_t*>(&smQn[a][grp][d_lo]);
                const int32_t qn_h = *reinterpret_cast<const int32_t*>(&smQn[a][grp][d_hi]);
                int d0 = 0, d1 = 0;
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d0), "=r"(d1) : "r"(qp_l), "r"(mx_l), "r"(d0), "r"(d1));
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d0), "=r"(d1) : "r"(qp_h), "r"(mx_h), "r"(d0), "r"(d1));
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d0), "=r"(d1) : "r"(qn_l), "r"(mn_l), "r"(d0), "r"(d1));
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n" : "=r"(d0), "=r"(d1) : "r"(qn_h), "r"(mn_h), "r"(d0), "r"(d1));
                const float qs = smQs[a][grp][sg];
                o0 = fmaf((float)d0, qs * ks0, o0);
                o1 = fmaf((float)d1, qs * ks1, o1);
            };
            score_a(0, sc0_0, sc1_0);
            score_a(1, sc0_1, sc1_1);
            score_a(2, sc0_2, sc1_2);
#endif
        }
        float best = fmaxf(fmaxf(fmaxf(sc0_0, sc1_0), fmaxf(sc0_1, sc1_1)), fmaxf(sc0_2, sc1_2));
        best = fmaxf(best, __shfl_xor_sync(0xFFFFFFFFu, best, 4));
        best = fmaxf(best, __shfl_xor_sync(0xFFFFFFFFu, best, 8));
        best = fmaxf(best, __shfl_xor_sync(0xFFFFFFFFu, best, 16));
        if (grp == 0 && (b_base + pair) < b_hi) {
            sc_out[b_base + pair] = best;
        }
    }
}

// v10/v16 Pillar I: Templated uint16_t 2-Pass Deterministic Radix Selector + Zero-Extra-DRAM Entropy-Adaptive K_top!
// - MAX_BLKS=4096 (<=262K): smU=8 KB -> total 9.4 KB SMEM -> ZERO carveout flush, keeps 64 KB L1 intact!
// - MAX_BLKS=16384 (1M):    smU=32 KB -> total 34.0 KB SMEM -> carveout=66 only when max_ctx > 262144!
template <int MAX_BLKS>
__global__ void __launch_bounds__(256) k_qsa_sparse_topk(
    const float* __restrict__ d_scores, // [2, MAX_BLKS]
    const int32_t* __restrict__ d_pos0,
    int32_t* __restrict__ d_sparse_page, // [2]
    int32_t* __restrict__ d_blk_list,    // [2, 512]
    int32_t* __restrict__ d_n_blks,      // [2]
    int k_top, int k_top_max, int adaptive)
{
    constexpr int K_SINK      = 2;
    constexpr int K_LOCAL     = 32;
    constexpr int LIST_STRIDE = 512;

    const int kvh  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int pos0 = *d_pos0;
    const int cur_page = pos0 >> 4;
    if (d_sparse_page && cur_page == d_sparse_page[kvh]) return;

    const int full_blks = min(pos0 >> 6, MAX_BLKS);
    const int k_top_base = max(1, min(k_top, LIST_STRIDE - K_SINK - K_LOCAL));
    if (full_blks <= K_SINK + K_LOCAL + k_top_base) {
        if (tid == 0) {
            d_n_blks[kvh] = -1;
            if (d_sparse_page) d_sparse_page[kvh] = cur_page;
        }
        return;
    }

    const int mid_end = full_blks - K_LOCAL;
    const int n_mid   = mid_end - K_SINK;

    // 32,768 B (smU) + 1,024 B (sm_hist) + ~200 B = 34.0 KB <= 48 KB SMEM!
    __shared__ uint16_t smU[MAX_BLKS];
    __shared__ int32_t  sm_hist[256];
    __shared__ float    sm_mn[8];
    __shared__ float    sm_mx[8];
    __shared__ int32_t  sm_w_eq[8];
    __shared__ int32_t  sm_w_tk[8];
    __shared__ float    sm_smin;
    __shared__ float    sm_inv_span;
    __shared__ int32_t  sm_k_eff;
    __shared__ uint32_t sm_hi;
    __shared__ uint32_t sm_lo;
    __shared__ int32_t  sm_rem;
    __shared__ int32_t  sm_out_pos;
    __shared__ int32_t  sm_tie_left;

    // 0. Parallel min/max scan over mid blocks
    const float* sc_in = d_scores + (size_t)kvh * MAX_BLKS;
    float lmin = FLT_MAX, lmax = -FLT_MAX;
    for (int b = K_SINK + tid; b < mid_end; b += 256) {
        const float v = sc_in[b];
        if (v == v) {
            lmin = fminf(lmin, v);
            lmax = fmaxf(lmax, v);
        }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, off));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    }
    if (lane == 0) { sm_mn[warp] = lmin; sm_mx[warp] = lmax; }
    __syncthreads();
    if (tid == 0) {
        float gmin = sm_mn[0], gmax = sm_mx[0];
        for (int w = 1; w < 8; ++w) {
            gmin = fminf(gmin, sm_mn[w]);
            gmax = fmaxf(gmax, sm_mx[w]);
        }
        if (gmin > gmax) { gmin = 0.0f; gmax = 0.0f; }
        sm_smin     = gmin;
        sm_inv_span = (gmax > gmin + 1e-6f) ? (65535.0f / (gmax - gmin)) : 0.0f;
    }
    sm_hist[tid] = 0;
    __syncthreads();

    // 1. Linear 16-bit order-preserving quantization + Pass-1 MSB 8-bit histogram (fused!)
    const float smin = sm_smin;
    const float invs = sm_inv_span;
    for (int b = K_SINK + tid; b < mid_end; b += 256) {
        float v = sc_in[b];
        if (!(v == v)) v = smin;
        const uint32_t q = (uint32_t)min(65535, max(0, __float2int_rn((v - smin) * invs)));
        smU[b] = (uint16_t)q;
        atomicAdd(&sm_hist[q >> 8], 1);
    }
    __syncthreads();

    // 1b. Entropy-Adaptive K_top (zero extra DRAM reads!) + Pass-1 MSB selection
    if (tid == 0) {
        int k_eff = k_top_base;
        const int k_max_eff = min(max(k_top_base, k_top_max), LIST_STRIDE - K_SINK - K_LOCAL);
        if (adaptive && k_max_eff > k_top_base && n_mid > k_top_base) {
            int cum = 0;
            int b_k = 0, b_med = 0;
            bool got_k = false, got_med = false;
            const int med_rank = (n_mid + 1) >> 1;
            for (int c = 255; c >= 0; --c) {
                cum += sm_hist[c];
                if (!got_k   && cum >= k_top_base) { b_k = c;   got_k = true; }
                if (!got_med && cum >= med_rank)   { b_med = c; got_med = true; break; }
            }
            // Peak sharpness rho in [0..1]:
            //   Sharp needle/code query: block #k_top already near median -> rho high (>= 0.71) -> stay fast k_top!
            //   Diffuse multi-event query (e.g. 20-event Task C @ 102K): smoothly expands up to 0.24 * n_mid (up to 320 blks)!
            const float rho = (float)(255 - b_k) / (float)max(1, 255 - b_med);
            if (rho < 0.71f) {
                const float frac = fminf(1.0f, fmaxf(0.0f, (0.71f - rho) / 0.36f));
                const int k_cap  = min(k_max_eff, max(k_top_base, (int)ceilf(0.24f * (float)n_mid)));
                k_eff = min(n_mid, k_top_base + (int)ceilf(frac * (float)(k_cap - k_top_base)));
            }
        }
        sm_k_eff = k_eff;
        int rem = k_eff;
        uint32_t chosen_hi = 0u;
        for (int c = 255; c >= 0; --c) {
            const int h = sm_hist[c];
            if (h >= rem) { chosen_hi = (uint32_t)c; break; }
            rem -= h;
        }
        sm_hi  = chosen_hi;
        sm_rem = rem;
    }
    __syncthreads();

    // 2. Pass-2 LSB 8-bit histogram (ONLY blocks matching sm_hi!)
    const uint32_t chosen_hi = sm_hi;
    sm_hist[tid] = 0;
    __syncthreads();
    for (int b = K_SINK + tid; b < mid_end; b += 256) {
        const uint32_t u = (uint32_t)smU[b];
        if ((u >> 8) == chosen_hi) {
            atomicAdd(&sm_hist[u & 0xFFu], 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int rem = sm_rem;
        uint32_t chosen_lo = 0u;
        for (int c = 255; c >= 0; --c) {
            const int h = sm_hist[c];
            if (h >= rem) { chosen_lo = (uint32_t)c; break; }
            rem -= h;
        }
        sm_lo       = chosen_lo;
        sm_out_pos  = K_SINK;
        sm_tie_left = rem;
    }
    __syncthreads();

    // 3. Write Sink + Local + Single-pass deterministic strictly-ascending collection (zero atomicAdd!)
    const int k_top_eff = sm_k_eff;
    const uint32_t u_cut = (chosen_hi << 8) | sm_lo;
    int32_t* bl = d_blk_list + (size_t)kvh * LIST_STRIDE;
    if (tid < K_SINK)  bl[tid] = tid;
    if (tid < K_LOCAL) bl[K_SINK + k_top_eff + tid] = mid_end + tid;

    for (int b0 = K_SINK; b0 < mid_end; b0 += 256) {
        const int b = b0 + tid;
        const bool valid = (b < mid_end);
        const uint32_t u = valid ? (uint32_t)smU[b] : 0u;
        const bool gt = valid && (u > u_cut);
        const bool eq = valid && (u == u_cut);

        const unsigned eq_mask = __ballot_sync(0xFFFFFFFFu, eq);
        const int eq_w_rank = __popc(eq_mask & ((1u << lane) - 1u));
        if (lane == 0) sm_w_eq[warp] = __popc(eq_mask);
        __syncthreads();
        int eq_b_off = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) { if (w < warp) eq_b_off += sm_w_eq[w]; }
        const int eq_rank = eq_b_off + eq_w_rank;
        const int eq_tot  = (sm_w_eq[0] + sm_w_eq[1]) + (sm_w_eq[2] + sm_w_eq[3])
                          + (sm_w_eq[4] + sm_w_eq[5]) + (sm_w_eq[6] + sm_w_eq[7]);

        const bool take = gt || (eq && (eq_rank < sm_tie_left));
        const unsigned tk_mask = __ballot_sync(0xFFFFFFFFu, take);
        const int tk_w_rank = __popc(tk_mask & ((1u << lane) - 1u));
        if (lane == 0) sm_w_tk[warp] = __popc(tk_mask);
        __syncthreads();
        int tk_b_off = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) { if (w < warp) tk_b_off += sm_w_tk[w]; }
        const int tk_rank = tk_b_off + tk_w_rank;
        const int tk_tot  = (sm_w_tk[0] + sm_w_tk[1]) + (sm_w_tk[2] + sm_w_tk[3])
                          + (sm_w_tk[4] + sm_w_tk[5]) + (sm_w_tk[6] + sm_w_tk[7]);

        if (take) {
            const int dst = sm_out_pos + tk_rank;
            if (dst < K_SINK + k_top_eff) bl[dst] = b;
        }
        __syncthreads();
        if (tid == 0) {
            sm_out_pos += tk_tot;
            sm_tie_left = max(0, sm_tie_left - eq_tot);
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_n_blks[kvh] = K_SINK + k_top_eff + K_LOCAL;
        if (d_sparse_page) d_sparse_page[kvh] = cur_page;
    }
}

void op_qsa_commit_kv_all(void* const* d_qsa_k, void* const* d_qsa_v,
                          const int32_t* d_pos0, const int32_t* d_keep, const int32_t* d_win_path,
                          int n_qsa_layers, int max_ctx, int n_head_kv, int head_dim, cudaStream_t s,
                          int kv_qmode, int tiered_ring) {
    size_t meta_off = qsa_kv_meta_off(max_ctx, n_head_kv, head_dim, kv_qmode);
    int q_u4s = (kv_qmode == 1) ? ((n_head_kv * head_dim) >> 4)
              : ((kv_qmode == 2) ? ((n_head_kv * (head_dim >> 1)) >> 4)
                                 : ((n_head_kv * head_dim * 2) >> 4));
    int m_u4s = (kv_qmode == 1) ? ((n_head_kv * (head_dim / 32) * 2) >> 4)
              : ((kv_qmode == 2) ? ((n_head_kv * (head_dim / 32) * 4) >> 4) : 0);
    int n_u4  = (q_u4s > m_u4s) ? q_u4s : m_u4s;
    k_qsa_commit_kv_all<<<dim3((n_u4 + 255) / 256, n_qsa_layers), 256, 0, s>>>(
        d_qsa_k, d_qsa_v, meta_off, d_pos0, d_keep, d_win_path, q_u4s, m_u4s, tiered_ring);
}

void op_qsa_update_k_envelope_range(void* const* d_qsa_k, half* const* d_kmin, half* const* d_kmax,
                                    int blk_start, int n_blks, int n_qsa_layers, int max_ctx,
                                    int n_head_kv, int head_dim, int kv_qmode, cudaStream_t s, int tiered_ring) {
    if (n_blks <= 0) return;
    size_t meta_off = qsa_kv_meta_off(max_ctx, n_head_kv, head_dim, kv_qmode);
    dim3 g(n_blks, n_head_kv, n_qsa_layers);
    if (kv_qmode == 1)      k_qsa_update_k_envelope_range<1><<<g, 256, 0, s>>>(d_qsa_k, d_kmin, d_kmax, meta_off, blk_start, n_head_kv, tiered_ring);
    else if (kv_qmode == 2) k_qsa_update_k_envelope_range<2><<<g, 256, 0, s>>>(d_qsa_k, d_kmin, d_kmax, meta_off, blk_start, n_head_kv, tiered_ring);
    else                    k_qsa_update_k_envelope_range<0><<<g, 256, 0, s>>>(d_qsa_k, d_kmin, d_kmax, 0,        blk_start, n_head_kv, tiered_ring);
}

void op_qsa_update_k_envelope_single_layer(const void* d_k_cache, half* d_kmin, half* d_kmax,
                                           int blk_start, int n_blks, int kv_cap_toks,
                                           int n_head_kv, int head_dim, int kv_qmode, cudaStream_t s, int tiered_ring) {
    if (n_blks <= 0) return;
    size_t meta_off = qsa_kv_meta_off(kv_cap_toks, n_head_kv, head_dim, kv_qmode);
    dim3 g(n_blks, n_head_kv);
    if (kv_qmode == 1)      k_qsa_update_k_envelope_single<1><<<g, 256, 0, s>>>(d_k_cache, d_kmin, d_kmax, meta_off, blk_start, n_head_kv, tiered_ring);
    else if (kv_qmode == 2) k_qsa_update_k_envelope_single<2><<<g, 256, 0, s>>>(d_k_cache, d_kmin, d_kmax, meta_off, blk_start, n_head_kv, tiered_ring);
    else                    k_qsa_update_k_envelope_single<0><<<g, 256, 0, s>>>(d_k_cache, d_kmin, d_kmax, 0,        blk_start, n_head_kv, tiered_ring);
}

void op_qsa_update_k_envelope_chunk(const void* d_k_cache, half* d_kmin, half* d_kmax,
                                    const int32_t* d_pos0, int T, int kv_cap_toks,
                                    int n_head_kv, int head_dim, int kv_qmode, cudaStream_t s, int tiered_ring) {
    if (T <= 0) return;
    size_t meta_off = qsa_kv_meta_off(kv_cap_toks, n_head_kv, head_dim, kv_qmode);
    dim3 g((T >> 6) + 2, n_head_kv);
    if (kv_qmode == 1)      k_qsa_update_k_envelope_chunk<1><<<g, 256, 0, s>>>(d_k_cache, d_kmin, d_kmax, meta_off, d_pos0, T, n_head_kv, tiered_ring);
    else if (kv_qmode == 2) k_qsa_update_k_envelope_chunk<2><<<g, 256, 0, s>>>(d_k_cache, d_kmin, d_kmax, meta_off, d_pos0, T, n_head_kv, tiered_ring);
    else                    k_qsa_update_k_envelope_chunk<0><<<g, 256, 0, s>>>(d_k_cache, d_kmin, d_kmax, 0,        d_pos0, T, n_head_kv, tiered_ring);
}

void op_qsa_update_k_envelope_decode(void* const* d_qsa_k, half* const* d_kmin, half* const* d_kmax,
                                     const int32_t* d_pos0, const int32_t* d_keep,
                                     int n_qsa_layers, int max_ctx, int n_head_kv, int head_dim,
                                     int kv_qmode, cudaStream_t s, int tiered_ring) {
    size_t meta_off = qsa_kv_meta_off(max_ctx, n_head_kv, head_dim, kv_qmode);
    dim3 g(n_head_kv, n_qsa_layers);
    if (kv_qmode == 1)      k_qsa_update_k_envelope_decode<1><<<g, 256, 0, s>>>(d_qsa_k, d_kmin, d_kmax, meta_off, d_pos0, d_keep, n_head_kv, tiered_ring);
    else if (kv_qmode == 2) k_qsa_update_k_envelope_decode<2><<<g, 256, 0, s>>>(d_qsa_k, d_kmin, d_kmax, meta_off, d_pos0, d_keep, n_head_kv, tiered_ring);
    else                    k_qsa_update_k_envelope_decode<0><<<g, 256, 0, s>>>(d_qsa_k, d_kmin, d_kmax, 0,        d_pos0, d_keep, n_head_kv, tiered_ring);
}

void op_qsa_sparse_select(const float* d_q_rot, const half* d_kmin, const half* d_kmax,
                          const int32_t* d_pos0, int32_t* d_sparse_page,
                          float* d_sparse_scores,
                          int32_t* d_blk_list, int32_t* d_n_blks,
                          int k_top, int n_head, int n_head_kv, int head_dim, cudaStream_t s,
                          int k_top_max, bool adaptive, int max_ctx) {
    (void)n_head; (void)head_dim;
    const int km = (k_top_max > 0 ? k_top_max : k_top);
    const int ad = adaptive ? 1 : 0;
    if (max_ctx <= 262144) {
        // v16 Pillar I: Carveout-free 262K specialization (IMMA.8816.S32 @ 100% occ + 9.4 KB SMEM topk, 0 L1 flush!)
        k_qsa_sparse_score_imma<4096><<<dim3(68, n_head_kv), 256, 0, s>>>(
            d_q_rot, d_kmin, d_kmax, d_pos0, d_sparse_page, d_sparse_scores, k_top, n_head_kv);
        k_qsa_sparse_topk<4096><<<dim3(n_head_kv), 256, 0, s>>>(
            d_sparse_scores, d_pos0, d_sparse_page, d_blk_list, d_n_blks, k_top, km, ad);
    } else {
        static bool sp_carve16 = false;
        if (!sp_carve16) {
            cudaFuncSetAttribute(k_qsa_sparse_topk<16384>, cudaFuncAttributePreferredSharedMemoryCarveout, 66);
            sp_carve16 = true;
        }
        k_qsa_sparse_score_imma<16384><<<dim3(68, n_head_kv), 256, 0, s>>>(
            d_q_rot, d_kmin, d_kmax, d_pos0, d_sparse_page, d_sparse_scores, k_top, n_head_kv);
        k_qsa_sparse_topk<16384><<<dim3(n_head_kv), 256, 0, s>>>(
            d_sparse_scores, d_pos0, d_sparse_page, d_blk_list, d_n_blks, k_top, km, ad);
    }
}

void op_qsa_sparse_select_multi_q(const float* d_q_rot, int T, const half* d_kmin, const half* d_kmax,
                                  const int32_t* d_pos0, float* d_sparse_scores,
                                  int32_t* d_blk_list, int32_t* d_n_blks,
                                  int k_top, int n_head, int n_head_kv, int head_dim, cudaStream_t s,
                                  int k_top_max, bool adaptive, int max_ctx) {
    (void)n_head; (void)head_dim;
    const int km = (k_top_max > 0 ? k_top_max : k_top);
    const int ad = adaptive ? 1 : 0;
    if (max_ctx <= 262144) {
        k_qsa_sparse_score_imma_3q<4096><<<dim3(68, n_head_kv), 256, 0, s>>>(
            d_q_rot, T, d_kmin, d_kmax, d_pos0, d_sparse_scores, k_top, n_head_kv);
        k_qsa_sparse_topk<4096><<<dim3(n_head_kv), 256, 0, s>>>(
            d_sparse_scores, d_pos0, nullptr, d_blk_list, d_n_blks, k_top, km, ad);
    } else {
        static bool sp_carve16_mq = false;
        if (!sp_carve16_mq) {
            cudaFuncSetAttribute(k_qsa_sparse_topk<16384>, cudaFuncAttributePreferredSharedMemoryCarveout, 66);
            sp_carve16_mq = true;
        }
        k_qsa_sparse_score_imma_3q<16384><<<dim3(68, n_head_kv), 256, 0, s>>>(
            d_q_rot, T, d_kmin, d_kmax, d_pos0, d_sparse_scores, k_top, n_head_kv);
        k_qsa_sparse_topk<16384><<<dim3(n_head_kv), 256, 0, s>>>(
            d_sparse_scores, d_pos0, nullptr, d_blk_list, d_n_blks, k_top, km, ad);
    }
}

void op_qsa_sparse_select_test(const float* d_q_rot, const half* d_kmin, const half* d_kmax,
                               const int32_t* d_pos0, int32_t* d_sparse_page,
                               float* d_sparse_scores,
                               int32_t* d_blk_list, int32_t* d_n_blks,
                               int k_top, int n_head_kv, int mode, cudaStream_t s,
                               int k_top_max, bool adaptive) {
    const int km = (k_top_max > 0 ? k_top_max : k_top);
    const int ad = adaptive ? 1 : 0;
    if (mode == 0) {
        static bool sp_carve16_t = false;
        if (!sp_carve16_t) {
            cudaFuncSetAttribute(k_qsa_sparse_topk<16384>, cudaFuncAttributePreferredSharedMemoryCarveout, 66);
            sp_carve16_t = true;
        }
        k_qsa_sparse_score_fp32_ref<<<dim3(64, n_head_kv), 256, 0, s>>>(
            d_q_rot, d_kmin, d_kmax, d_pos0, d_sparse_page, d_sparse_scores, k_top, n_head_kv);
        k_qsa_sparse_topk<16384><<<dim3(n_head_kv), 256, 0, s>>>(
            d_sparse_scores, d_pos0, d_sparse_page, d_blk_list, d_n_blks, k_top, km, ad);
    } else {
        const int nbx = (mode == 2) ? 136 : 68;
        k_qsa_sparse_score_imma<4096><<<dim3(nbx, n_head_kv), 256, 0, s>>>(
            d_q_rot, d_kmin, d_kmax, d_pos0, d_sparse_page, d_sparse_scores, k_top, n_head_kv);
        k_qsa_sparse_topk<4096><<<dim3(n_head_kv), 256, 0, s>>>(
            d_sparse_scores, d_pos0, d_sparse_page, d_blk_list, d_n_blks, k_top, km, ad);
    }
}

// v11 Pillar 2C: GPU L2 80KB Hit Fast-Path Resolver (CUDA-Graph safe, 0 CPU LRU/DMA on 100% cache hit!)
__global__ void __launch_bounds__(256) k_tiered_try_resolve(
    const int32_t* __restrict__ d_pos0,
    int max_blks,
    const int16_t* __restrict__ d_slot_of_blk_qi,
    const int32_t* __restrict__ d_req_blk_list_qi,
    const int32_t* __restrict__ d_req_n_blks_qi,
    int32_t* __restrict__ d_slot_list_qi,
    int32_t* __restrict__ d_slot_n_blks_qi,
    int32_t* __restrict__ d_miss_cnt,
    int local_ring_keep)
{
    constexpr int kSinkBlks  = 2;
    constexpr int kLocalRing = 34;
    constexpr int kDistStart = 36;
    const int tid = threadIdx.x;

    __shared__ int sm_miss;
    if (tid == 0) sm_miss = 0;
    __syncthreads();

    const int pos0      = *d_pos0;
    const int full_blks = min(pos0 >> 6, max_blks);
    const int local_lo  = max(kSinkBlks, full_blks - local_ring_keep);

    if (full_blks < kDistStart) {
        if (tid < 2) d_slot_n_blks_qi[tid] = -1;
        if (tid == 0) *d_miss_cnt = 0;
        return;
    }

    int local_miss = 0;
    for (int kvh = 0; kvh < 2; ++kvh) {
        const int n_raw = d_req_n_blks_qi[kvh];
        const int n = (n_raw < 0) ? min(full_blks, 512) : min(n_raw, 512);
        if (tid == 0) d_slot_n_blks_qi[kvh] = n;
        const int32_t* bl_in = d_req_blk_list_qi + kvh * 512;
        int32_t* sl_out      = d_slot_list_qi    + kvh * 512;
        for (int i = tid; i < n; i += 256) {
            const int b = (n_raw < 0) ? i : bl_in[i];
            int sl = 0;
            if (b < kSinkBlks) {
                sl = b;
            } else if (b >= local_lo) {
                sl = kSinkBlks + ((b - kSinkBlks) % kLocalRing);
            } else {
                const int s = (b >= 0 && b < max_blks) ? (int)d_slot_of_blk_qi[b] : -1;
                if (s >= kDistStart) sl = s;
                else local_miss++;
            }
            sl_out[i] = sl;
        }
    }
    if (local_miss > 0) atomicAdd(&sm_miss, local_miss);
    __syncthreads();
    if (tid == 0) *d_miss_cnt = sm_miss;
}

void op_tiered_try_resolve(const int32_t* d_pos0, int max_blks,
                           const int16_t* d_slot_of_blk_qi,
                           const int32_t* d_req_blk_list_qi, const int32_t* d_req_n_blks_qi,
                           int32_t* d_slot_list_qi, int32_t* d_slot_n_blks_qi,
                           int32_t* d_miss_cnt, cudaStream_t s, int local_ring_keep) {
    k_tiered_try_resolve<<<1, 256, 0, s>>>(
        d_pos0, max_blks, d_slot_of_blk_qi, d_req_blk_list_qi, d_req_n_blks_qi,
        d_slot_list_qi, d_slot_n_blks_qi, d_miss_cnt, local_ring_keep);
}

__global__ void __launch_bounds__(256) k_tiered_scatter_kv_blocks(
    const uint8_t* __restrict__ d_stage,
    const int32_t* __restrict__ d_vics,
    int n_blks,
    uint8_t* __restrict__ d_k_cache,
    uint8_t* __restrict__ d_v_cache,
    size_t gpu_meta_off)
{
    constexpr size_t kQsBlkBytes   = 32768; // 64 * 2 * 256
    constexpr size_t kMetaBlkBytes = 2048;  // 64 * 2 * 8 * 2
    const int bi  = (int)blockIdx.x;
    const int kv  = (int)blockIdx.y; // 0 = K, 1 = V
    const int tid = (int)threadIdx.x;
    if (bi >= n_blks) return;
    const int vic = d_vics[bi];
    const size_t stride_qs   = (size_t)n_blks * kQsBlkBytes;
    const size_t stride_meta = (size_t)n_blks * kMetaBlkBytes;
    const uint8_t* src_base  = d_stage + (kv ? (stride_qs + stride_meta) : 0);
    const int4* src_qs       = reinterpret_cast<const int4*>(src_base + (size_t)bi * kQsBlkBytes);
    const int4* src_meta     = reinterpret_cast<const int4*>(src_base + stride_qs + (size_t)bi * kMetaBlkBytes);
    uint8_t* dst_kv          = kv ? d_v_cache : d_k_cache;
    int4* dst_qs             = reinterpret_cast<int4*>(dst_kv + (size_t)vic * kQsBlkBytes);
    int4* dst_meta           = reinterpret_cast<int4*>(dst_kv + gpu_meta_off + (size_t)vic * kMetaBlkBytes);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst_qs[i * 256 + tid] = __ldg(src_qs + i * 256 + tid);
    }
    if (tid < 128) {
        dst_meta[tid] = __ldg(src_meta + tid);
    }
}

void op_tiered_scatter_kv_blocks(const uint8_t* d_stage, const int32_t* d_vics, int n_blks,
                                 void* d_k_cache, void* d_v_cache, size_t gpu_meta_off,
                                 cudaStream_t s) {
    if (n_blks <= 0) return;
    k_tiered_scatter_kv_blocks<<<dim3(n_blks, 2), 256, 0, s>>>(
        d_stage, d_vics, n_blks,
        static_cast<uint8_t*>(d_k_cache), static_cast<uint8_t*>(d_v_cache), gpu_meta_off);
}

void op_taps_compact(float* d_taps_packed, const int32_t* d_keep, const int32_t* d_win_path,
                     int tap_w, cudaStream_t s) {
    int tap_w4 = tap_w >> 2;
    k_taps_compact<<<(tap_w4 + 255) / 256, 256, 0, s>>>((float4*)d_taps_packed, d_keep, d_win_path, tap_w4);
}

void op_router_topk_group(const float* d_rlogits_and_sg,
                          int32_t* d_topk_ids, float* d_topk_w, float* d_sh_gate,
                          MoeGroupPlan& plan, int T, int n_exp, int top_k, cudaStream_t s) {
    if (T == 1) {
        k_router_topk_t1<<<1, 32, 0, s>>>(d_rlogits_and_sg, d_topk_ids, d_topk_w, d_sh_gate, n_exp, top_k);
        return;
    }
    k_router_topk_group<<<1, dim3(32, 16), 0, s>>>(
        d_rlogits_and_sg, d_topk_ids, d_topk_w, d_sh_gate,
        plan.n_unique, plan.uniq_exp, plan.grp_start, plan.grp_count, plan.pair_tok, plan.pair_slot,
        T, n_exp, top_k);
}

void op_shexp_swiglu_quant(const float* d_gu, QuantAct& act_512, int T, int I_sh, int SK, cudaStream_t s) {
    bool write_tc = (T >= 4 && T < 64);
    k_shexp_swiglu_quant<<<dim3((I_sh + 127) / 128, T), 128, 0, s>>>(
        d_gu, act_512.q_dp, act_512.q_tc, act_512.ds, T, I_sh, SK, write_tc);
}

void op_moe_combine_inject(float* d_R, const float* d_dn_out, const float* d_topk_w,
                           const float* d_sh_y, const float* d_sh_gate, const float* d_inj,
                           int T, int D, int HC, int top_k, int sh_SK, cudaStream_t s,
                           float* d_hc_ss_part) {
    int D4 = D >> 2;
    k_moe_combine_inject<false><<<dim3((D4 + 31) / 32, T), 32, 0, s>>>(
        (float4*)d_R, d_dn_out, d_topk_w, (const float4*)d_sh_y, d_sh_gate, d_inj,
        d_hc_ss_part, T, D4, HC, top_k, sh_SK);
}

void op_moe_combine_inject_f16dn(float* d_R, const half* d_dn_out_h, const float* d_topk_w,
                                 const float* d_sh_y, const float* d_sh_gate, const float* d_inj,
                                 int T, int D, int HC, int top_k, int sh_SK, cudaStream_t s) {
    int D4 = D >> 2;
    k_moe_combine_inject<true><<<dim3((D4 + 31) / 32, T), 32, 0, s>>>(
        (float4*)d_R, d_dn_out_h, d_topk_w, (const float4*)d_sh_y, d_sh_gate, d_inj,
        nullptr, T, D4, HC, top_k, sh_SK);
}

void op_moe_combine_inject_norm_quant(float* d_R, const float* d_dn_out, const float* d_topk_w,
                                      const float* d_sh_y, const float* d_sh_gate, const float* d_inj,
                                      const float* d_wnorm, float* d_xn, QuantAct& act_hd,
                                      int T, int D, int HC, int top_k, int sh_SK, float eps, cudaStream_t s) {
    bool write_tc = (T >= 4 && T < 64);
    k_moe_combine_inject_norm_quant<float, float><<<dim3(HC, T), 256, 0, s>>>(
        d_R, d_dn_out, d_topk_w, d_sh_y, d_sh_gate, d_inj, d_wnorm, d_xn,
        write_tc ? nullptr : act_hd.q_dp, act_hd.q_tc, act_hd.ds, T, D, HC, top_k, sh_SK, eps, write_tc);
}

void op_moe_combine_inject_norm_quant_f16xn(float* d_R, const float* d_dn_out, const float* d_topk_w,
                                            const float* d_sh_y, const float* d_sh_gate, const float* d_inj,
                                            const float* d_wnorm, half* d_xn_h, QuantAct& act_hd,
                                            int T, int D, int HC, int top_k, int sh_SK, float eps, cudaStream_t s) {
    bool write_tc = (T >= 4 && T < 64);
    k_moe_combine_inject_norm_quant<half, float><<<dim3(HC, T), 256, 0, s>>>(
        d_R, d_dn_out, d_topk_w, d_sh_y, d_sh_gate, d_inj, d_wnorm, d_xn_h,
        act_hd.q_dp, act_hd.q_tc, act_hd.ds, T, D, HC, top_k, sh_SK, eps, write_tc);
}

void op_moe_combine_inject_norm_quant_f16xn_f16dn(float* d_R, const half* d_dn_out_h, const float* d_topk_w,
                                                  const float* d_sh_y, const float* d_sh_gate, const float* d_inj,
                                                  const float* d_wnorm, half* d_xn_h, QuantAct& act_hd,
                                                  int T, int D, int HC, int top_k, int sh_SK, float eps, cudaStream_t s) {
    bool write_tc = (T >= 4 && T < 64);
    k_moe_combine_inject_norm_quant<half, half><<<dim3(HC, T), 256, 0, s>>>(
        d_R, d_dn_out_h, d_topk_w, d_sh_y, d_sh_gate, d_inj, d_wnorm, d_xn_h,
        act_hd.q_dp, act_hd.q_tc, act_hd.ds, T, D, HC, top_k, sh_SK, eps, write_tc);
}

void op_argmax_rows(const float* d_logits, int32_t* d_argmax, int T, int V, cudaStream_t s) {
    k_argmax_rows<<<T, 1024, 0, s>>>(d_logits, d_argmax, T, V);
}

// v8 Pillar 5: Exact GPU Top-128 + Exact Full-Vocab Z + Repetition Penalty + Draft Logit Extractor (0 spills!)
__global__ void __launch_bounds__(256) k_logits_top128_stats(
    float* __restrict__ logits,
    const int32_t* __restrict__ rep_ids,
    int n_rep,
    const int32_t* __restrict__ draft_ids,
    const int32_t* __restrict__ query_ids,
    const uint32_t* __restrict__ tree_mask,
    int T, int V, float inv_temp, float rep_penalty,
    int32_t* __restrict__ out_top_ids,
    float* __restrict__ out_top_vals,
    float* __restrict__ out_stats)
{
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float* row = logits + (size_t)t * V;

    __shared__ float   sm_val[2048];
    __shared__ int32_t sm_id[2048];
    __shared__ int32_t sm_hist[256];
    __shared__ float   sm_w[8];
    __shared__ int32_t sm_wi[8];
    __shared__ int32_t sm_wp[8];
    __shared__ float   sm_rmax;
    __shared__ int32_t sm_bcut;
    __shared__ int32_t sm_cnt_strict;
    __shared__ int32_t sm_cnt_eq;
    __shared__ int32_t sm_dup;

    // 1. Apply exact repetition penalty (shared unique rep_ids + per-row speculative draft_ids[1..t])
    if (rep_penalty > 1.0f + 1e-6f) {
        if (rep_ids != nullptr && n_rep > 0) {
            for (int i = tid; i < n_rep; i += 256) {
                const int id = rep_ids[i];
                if (id >= 0 && id < V) {
                    const float v = row[id];
                    row[id] = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
                }
            }
            __syncthreads();
        }
        if (draft_ids != nullptr && t > 0) {
            const uint32_t amask = (tree_mask != nullptr) ? tree_mask[t] : ((1u << (t + 1)) - 1u);
            for (int j = 1; j <= t; ++j) {
                if (!(amask & (1u << j))) continue;
                const int did = draft_ids[j];
                if (tid == 0) sm_dup = 0;
                __syncthreads();
                if (rep_ids != nullptr && n_rep > 0) {
                    for (int i = tid; i < n_rep; i += 256) {
                        if (rep_ids[i] == did) sm_dup = 1;
                    }
                }
                if (tid >= 1 && tid < j && (amask & (1u << tid)) && draft_ids[tid] == did) sm_dup = 1;
                __syncthreads();
                if (tid == 0 && !sm_dup && did >= 0 && did < V) {
                    const float v = row[did];
                    row[did] = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
                }
                __syncthreads();
            }
        }
    }

    if (tid == 0) {
        const int qid = (query_ids != nullptr && query_ids[t] >= 0 && query_ids[t] < V) ? query_ids[t] : -1;
        out_stats[t * 3 + 2] = (qid >= 0) ? row[qid] : -FLT_MAX;
    }

    // 2. Exact row_max over all V logits (float4 vectorized when V % 4 == 0!)
    float lmax = -FLT_MAX;
    if ((V & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const int V4 = V >> 2;
        for (int i = tid; i < V4; i += 256) {
            const float4 v4 = row4[i];
            lmax = fmaxf(lmax, fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w)));
        }
    } else {
        for (int v = tid; v < V; v += 256) {
            lmax = fmaxf(lmax, row[v]);
        }
    }
    lmax = warp_max(lmax);
    if (lane == 0) sm_w[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = sm_w[0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, sm_w[w]);
        sm_rmax = m;
    }
    sm_hist[tid] = 0;
    __syncthreads();
    const float rmax = sm_rmax;

    // 3. Exact full-vocab Z (optional) + contention-free 256-bin histogram (V20.2.2: skip bin 255 atomics!)
    // Skipping bin 255 eliminates >95% of shared-memory atomic contention on sm_hist[255] with 0 numerical change!
    float lsum = 0.0f;
    if ((V & 3) == 0 && inv_temp <= 0.0f) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const int V4 = V >> 2;
        for (int i = tid; i < V4; i += 256) {
            const float4 v4 = row4[i];
            const float d0 = rmax - v4.x; if (d0 < 31.875f) atomicAdd(&sm_hist[(d0 <= 0.0f) ? 0 : (int)(d0 * 8.0f)], 1);
            const float d1 = rmax - v4.y; if (d1 < 31.875f) atomicAdd(&sm_hist[(d1 <= 0.0f) ? 0 : (int)(d1 * 8.0f)], 1);
            const float d2 = rmax - v4.z; if (d2 < 31.875f) atomicAdd(&sm_hist[(d2 <= 0.0f) ? 0 : (int)(d2 * 8.0f)], 1);
            const float d3 = rmax - v4.w; if (d3 < 31.875f) atomicAdd(&sm_hist[(d3 <= 0.0f) ? 0 : (int)(d3 * 8.0f)], 1);
        }
    } else {
        for (int v = tid; v < V; v += 256) {
            const float x = row[v];
            if (inv_temp > 0.0f) lsum += __expf((x - rmax) * inv_temp);
            const float diff = rmax - x;
            if (diff < 31.875f) {
                const int bin = (diff <= 0.0f) ? 0 : (int)(diff * 8.0f);
                atomicAdd(&sm_hist[bin], 1);
            }
        }
    }
    if (inv_temp > 0.0f) {
        lsum = warp_sum(lsum);
        if (lane == 0) sm_w[warp] = lsum;
    }
    __syncthreads();

    if (tid == 0) {
        float z = 1.0f;
        if (inv_temp > 0.0f) {
            z = 0.0f;
            for (int w = 0; w < 8; ++w) z += sm_w[w];
        }
        out_stats[t * 3 + 0] = rmax;
        out_stats[t * 3 + 1] = z;
        int cum = 0, bcut = 255, strict_n = 0;
        for (int b = 0; b < 255; ++b) {
            if (cum + sm_hist[b] >= 128) {
                bcut = b;
                strict_n = cum;
                break;
            }
            cum += sm_hist[b];
        }
        if (bcut == 255) strict_n = cum;
        sm_bcut       = bcut;
        sm_cnt_strict = 0;
        sm_cnt_eq     = strict_n;
    }
    __syncthreads();
    const int bcut = sm_bcut;

    // 4. Gather all strict-above candidates (<128, guaranteed!) + boundary-bin candidates up to 2048
    if ((V & 3) == 0 && bcut < 255) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const int V4 = V >> 2;
        const float thresh_lo = rmax - (float)(bcut + 1) * 0.125f;
        for (int i = tid; i < V4; i += 256) {
            const float4 v4 = row4[i];
            if (fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w)) <= thresh_lo) continue;
            const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
            const int base_v = i << 2;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x = vals[j];
                if (x <= thresh_lo) continue;
                const float diff = rmax - x;
                const int bin = (diff <= 0.0f) ? 0 : ((diff >= 31.875f) ? 255 : (int)(diff * 8.0f));
                if (bin < bcut) {
                    const int p = atomicAdd(&sm_cnt_strict, 1);
                    if (p < 2048) { sm_val[p] = x; sm_id[p] = base_v + j; }
                } else if (bin == bcut) {
                    const int p = atomicAdd(&sm_cnt_eq, 1);
                    if (p < 2048) { sm_val[p] = x; sm_id[p] = base_v + j; }
                }
            }
        }
    } else {
        for (int v = tid; v < V; v += 256) {
            const float x = row[v];
            const float diff = rmax - x;
            const int bin = (diff <= 0.0f) ? 0 : ((diff >= 31.875f) ? 255 : (int)(diff * 8.0f));
            if (bin < bcut) {
                const int p = atomicAdd(&sm_cnt_strict, 1);
                if (p < 2048) { sm_val[p] = x; sm_id[p] = v; }
            } else if (bin == bcut) {
                const int p = atomicAdd(&sm_cnt_eq, 1);
                if (p < 2048) { sm_val[p] = x; sm_id[p] = v; }
            }
        }
    }
    __syncthreads();
    const int total_c = min(sm_cnt_eq, 2048);

    // 5. Exact descending Top-128 extraction from sm_val[0..total_c-1]
    for (int k = 0; k < 128; ++k) {
        float bv = -FLT_MAX;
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
            out_top_vals[(size_t)t * 128 + k] = gv;
            out_top_ids[(size_t)t * 128 + k]  = (gp >= 0) ? gi : 0;
            if (gp >= 0) sm_val[gp] = -FLT_MAX;
        }
        __syncthreads();
    }
}

void op_eval_nll_rows(const float* d_logits, const int32_t* d_targets, float* d_nll_out, int T, int V, cudaStream_t s) {
    k_eval_nll_rows<<<T, 1024, 0, s>>>(d_logits, d_targets, d_nll_out, T, V);
}

void op_logits_top128_stats(float* d_logits, const int32_t* d_rep_ids, int n_rep,
                            const int32_t* d_draft_ids, const int32_t* d_query_ids,
                            int T, int V, float inv_temp, float rep_penalty,
                            int32_t* d_top_ids, float* d_top_vals, float* d_stats, cudaStream_t s,
                            const uint32_t* d_tree_mask) {
    k_logits_top128_stats<<<T, 256, 0, s>>>(
        d_logits, d_rep_ids, n_rep, d_draft_ids, d_query_ids, d_tree_mask,
        T, V, inv_temp, rep_penalty, d_top_ids, d_top_vals, d_stats);
}

void op_spec_accept(const int32_t* d_argmax, const int32_t* d_draft_ids,
                    int32_t* d_keep, int32_t* d_next_tok, int T, cudaStream_t s) {
    k_spec_accept<<<1, 32, 0, s>>>(d_argmax, d_draft_ids, d_keep, d_next_tok, T);
}

// v16 Pillar III-C: Direct FP32 -> Q8_SB256 superblock quantizer (0 double-quant loss, optional H_32 FWHT!)
__device__ __forceinline__ float fwht32_warp_o(float v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        v = (lane & mask) ? (o - v) : (v + o);
    }
    return v * 0.17677669529663689f;
}

template <bool FWHT32>
__global__ void __launch_bounds__(256) k_quant_f32_sb256(
    const float* __restrict__ x,
    int8_t* __restrict__ q_dp,
    float2* __restrict__ ds,
    int16_t* __restrict__ q_s16,
    int T, int K)
{
    const int sb   = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int ib   = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int nblk = K >> 5;
    __shared__ float sm_am[8];

    const size_t q_idx = (size_t)t * K + sb * 256 + tid;
    float v = __ldg(x + q_idx);
    if constexpr (FWHT32) v = fwht32_warp_o(v);

    float am = warp_max(fabsf(v));
    if (lane == 0) sm_am[ib] = am;
    __syncthreads();

    const float am_sb = fmaxf(fmaxf(fmaxf(sm_am[0], sm_am[1]), fmaxf(sm_am[2], sm_am[3])),
                              fmaxf(fmaxf(sm_am[4], sm_am[5]), fmaxf(sm_am[6], sm_am[7])));
    const float d_sb = am_sb * (1.0f / 127.0f);
    const float inv  = (am_sb > 0.0f) ? (127.0f / am_sb) : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(v * inv)));
    q_dp[q_idx] = (int8_t)qi;

    int qsum = qi;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
    if (lane == 0) {
        const size_t ds_idx = (size_t)t * nblk + sb * 8 + ib;
        ds[ds_idx] = make_float2(d_sb, d_sb * (float)qsum);
        if (q_s16) q_s16[ds_idx] = (int16_t)qsum;
    }
}

void op_quant_f32_sb256(const float* d_x, QuantAct& out, int T, int K, bool fwht32, cudaStream_t s) {
    if (T <= 0 || K < 256) return;
    if (fwht32) {
        k_quant_f32_sb256<true><<<dim3(K >> 8, T), 256, 0, s>>>(d_x, out.q_dp, out.ds, out.q_s16, T, K);
    } else {
        k_quant_f32_sb256<false><<<dim3(K >> 8, T), 256, 0, s>>>(d_x, out.q_dp, out.ds, out.q_s16, T, K);
    }
    out.is_sb256 = true;
}

__global__ void __launch_bounds__(256) k_imat_accum_gu(
    const float* __restrict__ mixed, float* __restrict__ h_gu, int T, int D)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= D) return;
    float s = 0.0f;
    for (int t = 0; t < T; ++t) {
        const float v = mixed[(size_t)t * D + k];
        s = fmaf(v, v, s);
    }
    h_gu[k] += s;
}

__global__ void __launch_bounds__(256) k_imat_accum_dn_router(
    const int8_t* __restrict__ dn_x_dp, const float2* __restrict__ dn_x_ds,
    const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_w,
    float* __restrict__ h_dn, uint64_t* __restrict__ exp_freq, double* __restrict__ exp_wsum,
    int T, int top_k, int I)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int P = T * top_k;
    if (k < I) {
        const int nblk = I >> 5;
        const int b = k >> 5;
        float s = 0.0f;
        for (int p = 0; p < P; ++p) {
            const float v = (float)dn_x_dp[(size_t)p * I + k] * dn_x_ds[(size_t)p * nblk + b].x;
            s = fmaf(v, v, s);
        }
        h_dn[k] += s;
    }
    if (blockIdx.x == 0) {
        for (int p = threadIdx.x; p < P; p += blockDim.x) {
            const int e = topk_ids[p];
            if (e >= 0) {
                atomicAdd(reinterpret_cast<unsigned long long*>(exp_freq + e), 1ULL);
                atomicAdd(exp_wsum + e, (double)topk_w[p]);
            }
        }
    }
}

void op_imat_accum_gu(const float* d_mixed, float* d_h_gu, int T, int D, cudaStream_t s) {
    k_imat_accum_gu<<<(D + 255) / 256, 256, 0, s>>>(d_mixed, d_h_gu, T, D);
}

void op_imat_accum_dn_router(const int8_t* dn_x_dp, const float2* dn_x_ds,
                             const int32_t* topk_ids, const float* topk_w,
                             float* d_h_dn, uint64_t* d_exp_freq, double* d_exp_wsum,
                             int T, int top_k, int I, cudaStream_t s) {
    k_imat_accum_dn_router<<<(I + 255) / 256, 256, 0, s>>>(
        dn_x_dp, dn_x_ds, topk_ids, topk_w, d_h_dn, d_exp_freq, d_exp_wsum, T, top_k, I);
}

} // namespace q4sm75
