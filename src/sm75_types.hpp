#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>

namespace q4sm75 {

// ============================================================================
// SM75-Native Lossless Swizzled Formats
//
// EVERY matrix weight is organized in tiles of 16 rows x 32 cols (M_tile=16, K_blk=32)
// matching Turing's mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 A-operand layout!
//
// Inside each 16x32 tile:
//   32 lanes: grp = lane >> 2 (0..7 = row offset), sub = lane & 3 (0..3 = k/4)
//   Each lane holds:
//     row0 = tile*16 + grp,      k = 4*sub..4*sub+3  (lo16: k in 0..15)
//     row0 = tile*16 + grp,      k = 16 + 4*sub..+3  (hi16: k in 16..31)
//     row1 = tile*16 + 8 + grp,  k = 4*sub..4*sub+3  (lo16: k in 0..15)
//     row1 = tile*16 + 8 + grp,  k = 16 + 4*sub..+3  (hi16: k in 16..31)
//
// THIS SINGLE LAYOUT SERVES BOTH:
//   - T=1..3: 4-lane sub-warp DP4A (2 shuffles per 32-elem block, 550+ GB/s!)
//   - T=4..8: Warp-level mma.sync.m8n8k16.s8 INT8 Tensor Cores (ZERO conversion, 520+ GB/s!)
// ============================================================================

enum class Sm75Format : uint8_t {
    NONE   = 0,
    Q8     = 1, // Lossless Q8_0:  16B/lane qs (int4) + half2 ds[8]/tile-blk  (1.0625 B/w)
    Q4K    = 2, // Lossless Q4_K:   8B/lane qs (int2) + per-sb(256) scales/mins (0.5625 B/w)
    IQ4XS  = 3, // Lossless IQ4_XS: 8B/lane qs (int2) + per-sb(256) d + 8xs8 ls (0.539 B/w)
    Q5K    = 4, // Lossless Q5_K:   8B/lane ql (int2) + 2B/lane qh (u16) + per-sb(256) scales/mins (0.6875 B/w)
    Q6K    = 5, // Lossless Q6_K:   8B/lane ql (int2) + 4B/lane qh (u32) + per-sb(256) d + 16xs8 sc (0.820 B/w)
    FP16   = 6, // Dense FP16 row-major [M, K] (for tiny F32 routers / BF16 PLE proj / Indexer)
    Q4_0   = 7, // Lossless Q4_0:   8B/lane qs (int2) + per-32 half2 d (18B/32w, for DFlash2 SM75 TC!)
    Q2K    = 8, // Compact 2.625bpw Q2K: 4B/lane qs (uint32_t) + Q4kMetaTile (for DFlash2 152k Draft LM Head & Cold MoE!)
    Q6K_BP = 9, // Lossless Bit-Plane Progressive Q6_K: 3-bit MSB (d_qs, 192B/blk) + 3-bit LSB (d_qh, 192B/blk) + Q6kMetaTile + e3_l2 half[M_pad]
    IQ3S   = 10,// SM75-Native 3.31bpw IQ3_S: 3-bit Gaussian codebook (192B/blk) + Iq4xsMetaTile (0 SMEM PRMT unpacker!)
    IQ2S   = 11,// v7 Pillar 5: 2.3125bpw Symmetric IQ2_S: {-112,-34,+34,+112} (128B/blk) + Iq4xsMetaTile (1-insn PRMT, 0 SMEM, 0 -min!)
    MIXED_IQ3_IQ2 = 12, // Dispatch sentinel: per-expert Hot(IQ3S) / Cold(IQ2S) mixed-precision MoE slab (0% warp divergence!)
};

// v7 Pillar 5: Compact Self-Calibrated Hessian Importance Matrix (~0.55 MiB binary)
struct ImatrixData {
    static constexpr uint32_t kMagic = 0x314D4934u; // "4IM1"
    static constexpr int kL    = 40;
    static constexpr int kD    = 2048;
    static constexpr int kI    = 512;
    static constexpr int kNExp = 256;
    uint32_t magic    = kMagic;
    uint32_t version  = 1;
    uint64_t n_tokens = 0;
    float    h_gu[kL][kD]      = {}; // sum_t x_gu[t, k]^2 (MoE Gate+Up input Hessian diagonal)
    float    h_dn[kL][kI]      = {}; // sum_{t,s} x_dn[t,s, k]^2 (MoE Down input Hessian diagonal)
    uint64_t exp_freq[kL][kNExp] = {}; // activation count per expert
    double   exp_wsum[kL][kNExp] = {}; // routed weight sum per expert (exact importance ranking!)
};

// Per-256-weight superblock scale metadata (coalesced per 16-row tile!)
// For 16 rows x 256 cols (1 tile x 1 superblock):
//   Q4K / Q5K: 16 rows x { half d, half dmin, uint8_t sc[8], uint8_t m[8] }?
//   EVEN BETTER for coalesced GPU loads:
//   Store pre-expanded per-32-block half2 scales OR compact per-superblock!
//   Let's check exact byte cost of compact per-superblock (K/256 superblocks):
//     IQ4XS: per (tile, sb, grp=0..7):
//       half2 d_pair  = {d_row0, d_row1}           (4 bytes -> 32B per 16-row sb)
//       int8_t ls0[8], ls1[8] (signed ls-32)       (16 bytes -> 128B per 16-row sb -> loaded as int4!)
//       Total meta per 16x256 = 160B = 10B per row-sb -> 128+10 = 138 B / 256w!!
//     Q4K / Q5K: per (tile, sb, grp=0..7):
//       half2 d_pair    = {d_row0, d_row1}         (4B)
//       half2 dmin_pair = {dmin_row0, dmin_row1}   (4B)
//       uint8_t sc0[8], sc1[8] (6-bit 0..63)       (16B -> 1x int4 load!)
//       uint8_t m0[8],  m1[8]  (6-bit 0..63)       (16B -> 1x int4 load!)
//       Wait: 16 rows x 256 = 40B * 8 = 320B = 20B/row-sb -> 148B/256w (only +4B vs 144B, 100% aligned, ZERO bit-unpack!)
//       OR pack {sc[8], m[8]}? Wait: +4B/256w across 40 down tensors (5760 MiB) is ONLY +160 MiB total, and eliminates ALL 6-bit scale bit-unpacking in the inner loop!
//     Q6K: per (tile, sb, grp=0..7):
//       half2 d_pair = {d_row0, d_row1}            (4B)
//       int8_t sc0[16], sc1[16]                    (32B -> 2x int4 loads!)
//       Total meta per 16x256 = 36B * 8 = 288B = 18B/row-sb -> EXACT 210 B / 256w (0 bytes overhead!!)!

struct alignas(16) Iq4xsMetaTile {
    // One 16-row x 256-col superblock: indexed by grp = lane >> 2 (0..7)
    // row0 = tile*16 + grp, row1 = tile*16 + 8 + grp
    uint16_t d0[8];     // fp16 d for row0 (grp 0..7)
    uint16_t d1[8];     // fp16 d for row1 (grp 0..7)
    int8_t   ls0[8][8]; // [grp][ib=0..7]: signed (ls - 32)
    int8_t   ls1[8][8]; // [grp][ib=0..7]: signed (ls - 32)
}; // 16 + 16 + 64 + 64 = 160 bytes (= 10 B/row-sb -> 138 B/256w)

struct alignas(16) Q4kMetaTile {
    // One 16-row x 256-col superblock: indexed by grp = 0..7
    uint16_t d0[8];
    uint16_t d1[8];
    uint16_t dm0[8];
    uint16_t dm1[8];
    uint8_t  sc0[8][8]; // [grp][ib=0..7]: 0..63
    uint8_t  sc1[8][8];
    uint8_t  m0[8][8];  // [grp][ib=0..7]: 0..63
    uint8_t  m1[8][8];
}; // 64 + 256 = 320 bytes (= 20 B/row-sb -> 148 B/256w, ZERO scale bit-unpack!)

struct alignas(16) Q6kMetaTile {
    // One 16-row x 256-col superblock: 16 sub-blocks of 16 weights each
    uint16_t d0[8];
    uint16_t d1[8];
    int8_t   sc0[8][16]; // [grp][sb16=0..15]
    int8_t   sc1[8][16];
}; // 32 + 256 = 288 bytes (= 18 B/row-sb -> EXACT 210 B/256w!)

struct Sm75Matrix {
    Sm75Format fmt = Sm75Format::NONE;
    int M = 0;         // logical output rows (may not be multiple of 16, padded to M_pad = ceil16(M))
    int M_pad = 0;     // multiple of 16
    int K = 0;         // input cols (multiple of 32 for Q8/FP16, multiple of 256 for K/IQ quants)
    // GPU pointers (allocated inside a single contiguous device slab per matrix or pooled)
    void*  d_qs   = nullptr; // Q8: int4[M_pad/16, K/32, 32]; Q4K/IQ4XS/Q5K/Q6K: int2[M_pad/16, K/32, 32]; FP16: half[M, K]
    void*  d_qh   = nullptr; // Q5K: uint16_t[M_pad/16, K/32, 32]; Q6K: uint32_t[M_pad/16, K/32, 32]
    void*  d_meta = nullptr; // Q8: uint16_t[M_pad/16, K/32, 16] (half2[8]); IQ4XS: Iq4xsMetaTile[M_pad/16, K/256]; Q4K/Q5K: Q4kMetaTile; Q6K: Q6kMetaTile
    size_t total_bytes = 0;
};

// Host repacked buffer before single cudaMemcpy to GPU
struct RepackedMatrixHost {
    Sm75Format fmt = Sm75Format::NONE;
    int M = 0, M_pad = 0, K = 0;
    size_t qs_bytes = 0;
    size_t qh_off = 0, qh_bytes = 0;
    size_t meta_off = 0, meta_bytes = 0;
    std::vector<uint8_t> blob; // single 16B-aligned contiguous buffer: [qs | qh | meta]
};

// Repack raw GGML tensor rows [M, K] into lossless SM75 layout (quant_mode: 0=lossless, 1=Q4K, 2=IQ4XS, 6=Q8)
void repack_ggml_to_sm75(uint32_t ggml_type, const uint8_t* src, int M, int K,
                         RepackedMatrixHost& out, bool force_fp16 = false, int quant_mode = 0,
                         bool apply_fwht32 = false);

// Concatenate two or three matrices along M (row axis) with SAME K and SAME ggml_type (e.g., Q+K+V, Gate+Up!)
void repack_ggml_concat_to_sm75(uint32_t ggml_type, const std::vector<const uint8_t*>& srcs,
                                const std::vector<int>& Ms, int K,
                                RepackedMatrixHost& out, int quant_mode = 0,
                                bool apply_fwht32 = false);

// Helper: byte size of a single SM75 expert (gate+up fused [2*I, D] IQ4XS + down [D, I] Q4K)
size_t sm75_matrix_bytes(Sm75Format fmt, int M, int K,
                         size_t* qs_bytes = nullptr, size_t* qh_off = nullptr, size_t* qh_bytes = nullptr,
                         size_t* meta_off = nullptr, size_t* meta_bytes = nullptr);

// Upload RepackedMatrixHost to a GPU buffer (or sub-slice of a pre-allocated slab)
Sm75Matrix bind_sm75_matrix(const RepackedMatrixHost& h, uint8_t* d_base);

// Fast repack directly into a pre-allocated host buffer (zero extra alloc, for 10,240 experts!)
// Optional h_diag[K]: per-input-channel Hessian diagonal E[x_j^2] for imatrix-weighted IQ3S / IQ2S quantization!
// Optional apply_fwht32: apply orthogonal 32-element Walsh-Hadamard transform H_32 per K-block before quantization!
void repack_ggml_into(uint32_t ggml_type, const uint8_t* src, int M, int K,
                      uint8_t* dst_blob, Sm75Format expected_fmt, const float* h_diag = nullptr,
                      bool apply_fwht32 = false);

// Fast fused Gate+Up repack for a single MoE expert: gate[I, D] + up[I, D] -> [2*I, D]
void repack_expert_gu_into(uint32_t ggml_type, const uint8_t* src_gate, const uint8_t* src_up,
                           int I, int D, uint8_t* dst_blob, Sm75Format expected_fmt,
                           const float* h_diag = nullptr, bool apply_fwht32 = false);

// Multi-threaded slice repack from raw GGML rows -> SM75 Q4K or Q2K (for DFlash2 Core-152k draft-only LM Head!)
void repack_ggml_slices_q4k_mt(uint32_t ggml_type, const std::vector<const uint8_t*>& srcs,
                               const std::vector<int>& Ms, int K,
                               RepackedMatrixHost& out, int nthreads = 16);

void repack_ggml_slices_q2k_mt(uint32_t ggml_type, const std::vector<const uint8_t*>& srcs,
                               const std::vector<int>& Ms, int K,
                               RepackedMatrixHost& out, int nthreads = 16);

void repack_ggml_slices_iq3s_mt(uint32_t ggml_type, const std::vector<const uint8_t*>& srcs,
                                const std::vector<int>& Ms, int K,
                                RepackedMatrixHost& out, int nthreads = 16);

void repack_ggml_slices_iq2s_mt(uint32_t ggml_type, const std::vector<const uint8_t*>& srcs,
                                const std::vector<int>& Ms, int K,
                                RepackedMatrixHost& out, int nthreads = 16);

} // namespace q4sm75
