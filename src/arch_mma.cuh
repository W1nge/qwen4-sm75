#pragma once
// V20 ("Project Omni-Silicon"): Compile-Time Multi-Architecture PTX Primitives
// - __CUDA_ARCH__ < 800  (Turing sm_75): expands identically to V19 narrow m8n8k16.s8 / m16n8k8.f16 (0-byte regression!)
// - __CUDA_ARCH__ >= 800 (Ampere sm_80/86, Ada sm_89, Hopper sm_90, Blackwell sm_120):
//     native wide m16n8k32.s8 (4x fewer IMMA insns!), m16n8k16.s8 (Q6K 2x fewer!),
//     m16n8k16.f32 / m16n8k16.f16 (2x fewer HMMA insns!), and cp.async.cg 16B async copies.

#include <cstdint>

namespace q4sm75 {

// 16x8x32 INT8 MMA (zero accumulator): single-scale 32-elem blocks (Q8, Q4_0, Q4K, Q5K, IQ4XS, IQ3S, IQ2S)
// Register fragment contract matches load_weights_blk & warp_quantize_32_g bit-for-bit:
//   w00: rows 0..7,  k=0..15  | w10: rows 8..15, k=0..15
//   w01: rows 0..7,  k=16..31 | w11: rows 8..15, k=16..31
//   xb0: cols 0..7,  k=0..15  | xb1: cols 0..7,  k=16..31
//   d0,d1: row grp (0..7),   cols sub*2, sub*2+1
//   d2,d3: row grp+8 (8..15), cols sub*2, sub*2+1
__device__ __forceinline__ void imma_16x8x32_s8_zero(
    int& d0, int& d1, int& d2, int& d3,
    int32_t w00, int32_t w01, int32_t w10, int32_t w11,
    int32_t xb0, int32_t xb1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(w00), "r"(w10), "r"(w01), "r"(w11),
          "r"(xb0), "r"(xb1),
          "r"(0), "r"(0), "r"(0), "r"(0));
#else
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                 : "=r"(d0), "=r"(d1) : "r"(w00), "r"(xb0), "r"(0), "r"(0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                 : "=r"(d0), "=r"(d1) : "r"(w01), "r"(xb1), "r"(d0), "r"(d1));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                 : "=r"(d2), "=r"(d3) : "r"(w10), "r"(xb0), "r"(0), "r"(0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                 : "=r"(d2), "=r"(d3) : "r"(w11), "r"(xb1), "r"(d2), "r"(d3));
#endif
}

// 16x8x32 INT8 MMA (in-place accumulate): d += A * B
__device__ __forceinline__ void imma_16x8x32_s8_acc(
    int& d0, int& d1, int& d2, int& d3,
    int32_t w00, int32_t w01, int32_t w10, int32_t w11,
    int32_t xb0, int32_t xb1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(w00), "r"(w10), "r"(w01), "r"(w11),
          "r"(xb0), "r"(xb1));
#else
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d0), "+r"(d1) : "r"(w00), "r"(xb0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d0), "+r"(d1) : "r"(w01), "r"(xb1));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d2), "+r"(d3) : "r"(w10), "r"(xb0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d2), "+r"(d3) : "r"(w11), "r"(xb1));
#endif
}

// 16x8x16 INT8 MMA (zero accumulator): for Q6_K dual 16-elem sub-scales (cuts 4 -> 2 insns on sm_80+)
__device__ __forceinline__ void imma_16x8x16_s8_zero(
    int& d0, int& d1, int& d2, int& d3,
    int32_t w0, int32_t w1, int32_t xb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(w0), "r"(w1), "r"(xb),
          "r"(0), "r"(0), "r"(0), "r"(0));
#else
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                 : "=r"(d0), "=r"(d1) : "r"(w0), "r"(xb), "r"(0), "r"(0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                 : "=r"(d2), "=r"(d3) : "r"(w1), "r"(xb), "r"(0), "r"(0));
#endif
}

// 16x8x16 INT8 MMA (in-place accumulate)
__device__ __forceinline__ void imma_16x8x16_s8_acc(
    int& d0, int& d1, int& d2, int& d3,
    int32_t w0, int32_t w1, int32_t xb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(w0), "r"(w1), "r"(xb));
#else
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d0), "+r"(d1) : "r"(w0), "r"(xb));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d2), "+r"(d3) : "r"(w1), "r"(xb));
#endif
}

// 16x8x16 FP16->FP32 HMMA (replaces 2x m16n8k8.f32 on sm_80+)
// Fragment contract:
//   a0: rows 0..7,  k=0..7  | a1: rows 8..15, k=0..7
//   a2: rows 0..7,  k=8..15 | a3: rows 8..15, k=8..15
//   b0: cols 0..7,  k=0..7  | b1: cols 0..7,  k=8..15
__device__ __forceinline__ void hmma_16x8x16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a0), "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a2), "r"(a3), "r"(b1));
#endif
}

// 16x8x16 FP16->FP16 HMMA (replaces 2x m16n8k8.f16 on sm_80+)
// Fragment contract: same A/B as above; c0 = rows 0..7 (half2), c1 = rows 8..15 (half2)
__device__ __forceinline__ void hmma_16x8x16_f16(
    uint32_t& c0, uint32_t& c1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(c0), "+r"(c1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                 : "+r"(c0), "+r"(c1) : "r"(a0), "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                 : "+r"(c0), "+r"(c1) : "r"(a2), "r"(a3), "r"(b1));
#endif
}

// Ampere+ cp.async 16-byte global->shared copy (bypasses RF, cuts register pressure in Prefill)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr, bool pred) {
    if (pred) {
        uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr) : "memory");
    } else {
        *reinterpret_cast<int4*>(smem_ptr) = make_int4(0, 0, 0, 0);
    }
}
__device__ __forceinline__ void cp_async_cg_16b_cond(void* smem_ptr, const void* gmem_ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#endif

} // namespace q4sm75
