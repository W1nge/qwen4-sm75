#include "sm75_types.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace q4sm75 {

static inline size_t align16(size_t n) { return (n + 15) & ~size_t(15); }
static inline int ceil16(int n) { return (n + 15) & ~15; }

size_t sm75_matrix_bytes(Sm75Format fmt, int M, int K,
                         size_t* out_qs, size_t* out_qh_off, size_t* out_qh,
                         size_t* out_meta_off, size_t* out_meta) {
    int M_pad = ceil16(M);
    size_t ntiles = (size_t)(M_pad / 16);
    size_t nblk32 = (size_t)(K / 32);
    size_t nsb256 = (size_t)(K / 256);
    size_t qs = 0, qh = 0, meta = 0;

    switch (fmt) {
        case Sm75Format::Q8:
            qs   = ntiles * nblk32 * 32 * 16; // int4 per lane
            qh   = 0;
            meta = ntiles * nblk32 * 16 * sizeof(uint16_t); // 8 x half2
            break;
        case Sm75Format::Q4K:
            qs   = ntiles * nblk32 * 32 * 8;  // int2 per lane (16 nibbles)
            qh   = 0;
            meta = ntiles * nsb256 * sizeof(Q4kMetaTile);
            break;
        case Sm75Format::IQ4XS:
            qs   = ntiles * nblk32 * 32 * 8;  // int2 per lane (16 nibbles)
            qh   = 0;
            meta = ntiles * nsb256 * sizeof(Iq4xsMetaTile);
            break;
        case Sm75Format::Q5K:
            qs   = ntiles * nblk32 * 32 * 8;  // int2 per lane (low 4 bits)
            qh   = ntiles * nblk32 * 32 * 2;  // uint16_t per lane (high 5th bit)
            meta = ntiles * nsb256 * sizeof(Q4kMetaTile);
            break;
        case Sm75Format::Q6K:
            qs   = ntiles * nblk32 * 32 * 8;  // int2 per lane (low 4 bits)
            qh   = ntiles * nblk32 * 32 * 4;  // uint32_t per lane (high 2 bits x 16)
            meta = ntiles * nsb256 * sizeof(Q6kMetaTile);
            break;
        case Sm75Format::FP16:
            qs   = (size_t)M_pad * (size_t)K * 2;
            qh   = 0;
            meta = 0;
            break;
        case Sm75Format::Q4_0:
            qs   = ntiles * nblk32 * 32 * 8;               // int2 per lane (16 nibbles)
            qh   = 0;
            meta = ntiles * nblk32 * 16 * sizeof(uint16_t); // 8 x half2 d
            break;
        case Sm75Format::Q2K:
            qs   = ntiles * nblk32 * 32 * 4;               // uint32_t per lane (16 x 2-bit weights!)
            qh   = 0;
            meta = ntiles * nsb256 * sizeof(Q4kMetaTile);  // reuses 6-bit superblock scale/min meta (2.625 bpw!)
            break;
        case Sm75Format::Q6K_BP:
            qs   = ntiles * nblk32 * 48 * 4;               // 3-bit MSB: 32 x u32 (lo2) + 32 x u16 (b2) = 192 B/blk
            qh   = ntiles * nblk32 * 48 * 4;               // 3-bit LSB: 32 x u32 (lo2) + 32 x u16 (b2) = 192 B/blk
            meta = ntiles * nsb256 * sizeof(Q6kMetaTile) + (size_t)M_pad * sizeof(uint16_t); // + per-row FP16 e3_l2 norm!
            break;
        case Sm75Format::IQ3S:
            qs   = ntiles * nblk32 * 48 * 4;               // 3-bit Gaussian codebook: 192 B/blk
            qh   = 0;
            meta = ntiles * nsb256 * sizeof(Iq4xsMetaTile);// 160 B per 16x256 sb -> 3.3125 bpw!
            break;
        case Sm75Format::IQ2S:
            qs   = ntiles * nblk32 * 32 * 4;               // 2-bit symmetric Gaussian codebook: 128 B/blk (4 B/lane!)
            qh   = 0;
            meta = ntiles * nsb256 * sizeof(Iq4xsMetaTile);// 160 B per 16x256 sb -> 2.3125 bpw (0 -min FMA!)
            break;
        default:
            throw std::runtime_error("Invalid Sm75Format");
    }

    size_t qh_off = align16(qs);
    size_t meta_off = align16(qh_off + qh);
    size_t total = align16(meta_off + meta);
    if (out_qs) *out_qs = qs;
    if (out_qh_off) *out_qh_off = qh_off;
    if (out_qh) *out_qh = qh;
    if (out_meta_off) *out_meta_off = meta_off;
    if (out_meta) *out_meta = meta;
    return total;
}

Sm75Matrix bind_sm75_matrix(const RepackedMatrixHost& h, uint8_t* d_base) {
    Sm75Matrix m;
    m.fmt = h.fmt;
    m.M = h.M;
    m.M_pad = h.M_pad;
    m.K = h.K;
    m.d_qs = d_base;
    m.d_qh = h.qh_bytes ? (d_base + h.qh_off) : nullptr;
    m.d_meta = h.meta_bytes ? (d_base + h.meta_off) : nullptr;
    m.total_bytes = h.blob.size();
    return m;
}

// ============================================================================
// Core Tile Packers (exact bit-for-bit preservation of GGML weights)
//
// For a 16-row x 32-col block (tile t, block b):
//   lane = grp * 4 + sub   (grp in 0..7, sub in 0..3)
//   row0 = t*16 + grp,  row1 = t*16 + 8 + grp
//   lo16 elements for this lane: k_in_32 = 4*sub .. 4*sub+3       (4 elements)
//   hi16 elements for this lane: k_in_32 = 16 + 4*sub .. 16+4*sub+3 (4 elements)
// ============================================================================

static void pack_q8_tile_block(const uint8_t* src_row0, const uint8_t* src_row1,
                               int K, int b, uint8_t* dst_qs_tile_blk, uint16_t* dst_meta_tile_blk,
                               int grp) {
    // src_row* points to start of that row in GGML Q8_0 (34B per 32-elem block), or nullptr if padded row
    const uint8_t* b0 = src_row0 ? (src_row0 + (size_t)b * 34) : nullptr;
    const uint8_t* b1 = src_row1 ? (src_row1 + (size_t)b * 34) : nullptr;
    dst_meta_tile_blk[2 * grp + 0] = b0 ? read_u16(b0) : 0;
    dst_meta_tile_blk[2 * grp + 1] = b1 ? read_u16(b1) : 0;

    for (int sub = 0; sub < 4; ++sub) {
        int lane = grp * 4 + sub;
        uint8_t* out = dst_qs_tile_blk + lane * 16;
        if (b0) {
            std::memcpy(out + 0, b0 + 2 + 4 * sub, 4);      // row0 lo16
            std::memcpy(out + 4, b0 + 2 + 16 + 4 * sub, 4); // row0 hi16
        } else {
            std::memset(out + 0, 0, 8);
        }
        if (b1) {
            std::memcpy(out + 8,  b1 + 2 + 4 * sub, 4);      // row1 lo16
            std::memcpy(out + 12, b1 + 2 + 16 + 4 * sub, 4); // row1 hi16
        } else {
            std::memset(out + 8, 0, 8);
        }
    }
}

// Helper: pack 8 nibbles (lo4 = elem 0..3, hi4 = elem 16..19) into 1 uint32_t!
// WAIT: look at how we unpack in CUDA:
//   - For IQ4_XS (512B 2-nibble LUT lut2[byte]):
//     Each byte holds 2 consecutive elements!
//     w00 (lo16, 4 bytes) = lut2[byte0] | (lut2[byte1] << 16) -> byte0 = elem0 | (elem1<<4), byte1 = elem2 | (elem3<<4)!
//     w01 (hi16, 4 bytes) = lut2[byte2] | (lut2[byte3] << 16) -> byte2 = elem16 | (elem17<<4), byte3 = elem18 | (elem19<<4)!
//     So pk.x (4 bytes) = { (e0|e1<<4), (e2|e3<<4), (e16|e17<<4), (e18|e19<<4) }!
//   - For Q4_K / Q5_K / Q6_K (zero-LUT mask & shift!):
//     w00 (lo16, 4 bytes) = pk.x & 0x0F0F0F0F -> low nibbles of bytes 0..3 = elem 0, 1, 2, 3!
//     w01 (hi16, 4 bytes) = (pk.x >> 4) & 0x0F0F0F0F -> high nibbles of bytes 0..3 = elem 16, 17, 18, 19!
//     So pk.x (4 bytes) = { (e0|e16<<4), (e1|e17<<4), (e2|e18<<4), (e3|e19<<4) }!
// Notice how BOTH conventions pack 8 nibbles into 32 bits cleanly, tailored for MINIMUM instructions per format!

static inline uint32_t pack8_iq4_lut(const uint8_t q[32], int sub) {
    int k0 = 4 * sub;
    int k1 = 16 + 4 * sub;
    uint32_t b0 = (q[k0 + 0] & 15u) | ((q[k0 + 1] & 15u) << 4);
    uint32_t b1 = (q[k0 + 2] & 15u) | ((q[k0 + 3] & 15u) << 4);
    uint32_t b2 = (q[k1 + 0] & 15u) | ((q[k1 + 1] & 15u) << 4);
    uint32_t b3 = (q[k1 + 2] & 15u) | ((q[k1 + 3] & 15u) << 4);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

static inline uint32_t pack8_linear_nibs(const uint8_t q[32], int sub) {
    int k0 = 4 * sub;
    int k1 = 16 + 4 * sub;
    uint32_t b0 = (q[k0 + 0] & 15u) | ((q[k1 + 0] & 15u) << 4);
    uint32_t b1 = (q[k0 + 1] & 15u) | ((q[k1 + 1] & 15u) << 4);
    uint32_t b2 = (q[k0 + 2] & 15u) | ((q[k1 + 2] & 15u) << 4);
    uint32_t b3 = (q[k0 + 3] & 15u) | ((q[k1 + 3] & 15u) << 4);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Pack 16 x 3-bit values for 1 lane (row0 lo/hi + row1 lo/hi) into 4B lo2 (Q2K order) + 2B b2!
static inline void pack16_q3_lane(const uint8_t q0[32], const uint8_t q1[32], int sub,
                                  uint32_t& out_lo2, uint16_t& out_b2) {
    uint32_t pk = 0;
    uint16_t hb = 0;
    int k0 = 4 * sub, k1 = 16 + 4 * sub;
    for (int j = 0; j < 4; ++j) {
        uint32_t v00 = q0[k0 + j] & 7u;
        uint32_t v01 = q0[k1 + j] & 7u;
        uint32_t v10 = q1[k0 + j] & 7u;
        uint32_t v11 = q1[k1 + j] & 7u;
        uint32_t blo = (v00 & 3u) | ((v01 & 3u) << 2) | ((v10 & 3u) << 4) | ((v11 & 3u) << 6);
        pk |= (blo << (8 * j));
        hb |= (uint16_t)(((v00 >> 2) & 1u) << (0  + j));
        hb |= (uint16_t)(((v01 >> 2) & 1u) << (4  + j));
        hb |= (uint16_t)(((v10 >> 2) & 1u) << (8  + j));
        hb |= (uint16_t)(((v11 >> 2) & 1u) << (12 + j));
    }
    out_lo2 = pk;
    out_b2  = hb;
}

// Extract raw 256 elements of a GGML superblock into sub-blocks of 32 for each format
static void extract_iq4_xs_row_sb(const uint8_t* blk, uint16_t& d_out, int8_t ls_out[8], uint8_t q_out[8][32]) {
    d_out = read_u16(blk);
    uint16_t sh = read_u16(blk + 2);
    const uint8_t* sl = blk + 4;
    const uint8_t* qs = blk + 8;
    for (int ib = 0; ib < 8; ++ib) {
        int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        ls_out[ib] = (int8_t)(ls - 32);
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = qs[16 * ib + j];
            q_out[ib][j]      = byte & 15;
            q_out[ib][j + 16] = byte >> 4;
        }
    }
}

static void dequant_iq4_xs_sb(const uint8_t* blk, float* dst) {
    static constexpr int8_t kIQ[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    uint16_t d_h = 0;
    int8_t ls[8]{};
    uint8_t q[8][32]{};
    extract_iq4_xs_row_sb(blk, d_h, ls, q);
    float d = fp16_to_fp32(d_h);
    for (int ib = 0; ib < 8; ++ib) {
        float dl = d * (float)ls[ib];
        for (int j = 0; j < 32; ++j) {
            dst[ib * 32 + j] = dl * (float)kIQ[q[ib][j] & 15u];
        }
    }
}

static void extract_q4k_row_sb(const uint8_t* blk, uint16_t& d_out, uint16_t& dm_out,
                               uint8_t sc_out[8], uint8_t m_out[8], uint8_t q_out[8][32]) {
    d_out = read_u16(blk);
    dm_out = read_u16(blk + 2);
    const uint8_t* scales = blk + 4;
    const uint8_t* qs = blk + 16;
    for (int g = 0; g < 4; ++g) {
        get_scale_min_k4(2 * g,     scales, sc_out[2 * g],     m_out[2 * g]);
        get_scale_min_k4(2 * g + 1, scales, sc_out[2 * g + 1], m_out[2 * g + 1]);
        for (int l = 0; l < 32; ++l) {
            uint8_t byte = qs[32 * g + l];
            q_out[2 * g][l]     = byte & 15;
            q_out[2 * g + 1][l] = byte >> 4;
        }
    }
}

static void extract_q5k_row_sb(const uint8_t* blk, uint16_t& d_out, uint16_t& dm_out,
                               uint8_t sc_out[8], uint8_t m_out[8], uint8_t ql_out[8][32], uint8_t qh_out[8][32]) {
    d_out = read_u16(blk);
    dm_out = read_u16(blk + 2);
    const uint8_t* scales = blk + 4;
    const uint8_t* qh = blk + 16;
    const uint8_t* qs = blk + 48;
    for (int g = 0; g < 4; ++g) {
        get_scale_min_k4(2 * g,     scales, sc_out[2 * g],     m_out[2 * g]);
        get_scale_min_k4(2 * g + 1, scales, sc_out[2 * g + 1], m_out[2 * g + 1]);
        for (int l = 0; l < 32; ++l) {
            uint8_t byte = qs[32 * g + l];
            ql_out[2 * g][l]     = byte & 15;
            qh_out[2 * g][l]     = (qh[l] >> (2 * g)) & 1;
            ql_out[2 * g + 1][l] = byte >> 4;
            qh_out[2 * g + 1][l] = (qh[l] >> (2 * g + 1)) & 1;
        }
    }
}

static void extract_q6k_row_sb(const uint8_t* blk, uint16_t& d_out, int8_t sc_out[16],
                               uint8_t ql_out[8][32], uint8_t qh_out[8][32]) {
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t* sc = (const int8_t*)(blk + 192);
    d_out = read_u16(blk + 208);
    std::memcpy(sc_out, sc, 16);
    for (int n = 0; n < 2; ++n) {
        for (int l = 0; l < 32; ++l) {
            uint8_t h = qh[32 * n + l];
            uint8_t a = ql[64 * n + l];
            uint8_t c = ql[64 * n + 32 + l];
            // elements at 128*n + l + {0, 32, 64, 96} -> blocks 4*n + {0, 1, 2, 3}
            ql_out[4 * n + 0][l] = a & 15;  qh_out[4 * n + 0][l] = (h >> 0) & 3;
            ql_out[4 * n + 1][l] = c & 15;  qh_out[4 * n + 1][l] = (h >> 2) & 3;
            ql_out[4 * n + 2][l] = a >> 4;  qh_out[4 * n + 2][l] = (h >> 4) & 3;
            ql_out[4 * n + 3][l] = c >> 4;  qh_out[4 * n + 3][l] = (h >> 6) & 3;
        }
    }
}

// v8 Pillar 3: Orthogonal 32-element Walsh-Hadamard Transform H_32 (symmetric: H_32^T == H_32, H_32^2 == I!)
// Matches GPU fwht32_warp() bit-for-bit across all 32 lanes (masks 1, 2, 4, 8, 16) -> destroys channel outliers!
static inline void fwht32_inplace(float* x) {
    for (int len = 1; len < 32; len <<= 1) {
        for (int i = 0; i < 32; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    constexpr float kInvSqrt32 = 0.17677669529663689f;
    for (int i = 0; i < 32; ++i) x[i] *= kInvSqrt32;
}

// Generic row-getter abstraction so concat & single matrices share exact same packer!
template <class RowPtrFn>
static void repack_impl(uint32_t ggml_type, RowPtrFn&& row_ptr, int M, int K,
                        uint8_t* dst_blob, Sm75Format fmt, const float* h_diag = nullptr,
                        bool apply_fwht32 = false) {
    size_t qs_bytes = 0, qh_off = 0, qh_bytes = 0, meta_off = 0, meta_bytes = 0;
    sm75_matrix_bytes(fmt, M, K, &qs_bytes, &qh_off, &qh_bytes, &meta_off, &meta_bytes);

    int M_pad = ceil16(M);
    int ntiles = M_pad / 16;
    int nblk32 = K / 32;
    int nsb256 = K / 256;

    uint8_t* dst_qs = dst_blob;
    uint8_t* dst_qh = dst_blob + qh_off;
    uint8_t* dst_meta = dst_blob + meta_off;

    if (fmt == Sm75Format::FP16) {
        uint16_t* out = (uint16_t*)dst_qs;
        std::vector<float> tmp_f;
        for (int r = 0; r < M; ++r) {
            const uint8_t* src = row_ptr(r);
            uint16_t* dst_r = out + (size_t)r * K;
            if (ggml_type == GGML_F32) {
                const float* f = (const float*)src;
                for (int k = 0; k < K; ++k) dst_r[k] = fp32_to_fp16(f[k]);
            } else if (ggml_type == GGML_BF16) {
                const uint16_t* b = (const uint16_t*)src;
                for (int k = 0; k < K; ++k) dst_r[k] = fp32_to_fp16(bf16_to_fp32(b[k]));
            } else if (ggml_type == GGML_F16) {
                std::memcpy(dst_r, src, (size_t)K * 2);
            } else if (ggml_type == GGML_Q8_0) {
                tmp_f.resize(K);
                for (int b = 0; b < K / 32; ++b) dequant_q8_0(src + (size_t)b * 34, tmp_f.data() + b * 32);
                for (int k = 0; k < K; ++k) dst_r[k] = fp32_to_fp16(tmp_f[k]);
            } else {
                throw std::runtime_error("repack FP16 unsupported source type");
            }
        }
        return;
    }

    if (fmt == Sm75Format::Q4_0 && ggml_type == 2 /* GGML_Q4_0 */) {
        uint32_t* qs32 = (uint32_t*)dst_qs;
        uint16_t* meta16 = (uint16_t*)dst_meta;
        for (int t = 0; t < ntiles; ++t) {
            for (int grp = 0; grp < 8; ++grp) {
                int r0 = t * 16 + grp;
                int r1 = t * 16 + 8 + grp;
                const uint8_t* p0 = (r0 < M) ? row_ptr(r0) : nullptr;
                const uint8_t* p1 = (r1 < M) ? row_ptr(r1) : nullptr;
                for (int b = 0; b < nblk32; ++b) {
                    size_t tb = (size_t)t * nblk32 + b;
                    uint8_t q0[32]{}, q1[32]{};
                    uint16_t d0 = 0, d1 = 0;
                    if (p0) {
                        const uint8_t* blk = p0 + (size_t)b * 18;
                        d0 = read_u16(blk);
                        for (int j = 0; j < 16; ++j) { q0[j] = blk[2 + j] & 15; q0[16 + j] = blk[2 + j] >> 4; }
                    } else {
                        std::memset(q0, 8, 32); // 8 - 8 = 0 for padded rows!
                    }
                    if (p1) {
                        const uint8_t* blk = p1 + (size_t)b * 18;
                        d1 = read_u16(blk);
                        for (int j = 0; j < 16; ++j) { q1[j] = blk[2 + j] & 15; q1[16 + j] = blk[2 + j] >> 4; }
                    } else {
                        std::memset(q1, 8, 32);
                    }
                    meta16[tb * 16 + grp * 2 + 0] = d0;
                    meta16[tb * 16 + grp * 2 + 1] = d1;
                    uint32_t* blk_out = qs32 + tb * 64;
                    for (int sub = 0; sub < 4; ++sub) {
                        int lane = grp * 4 + sub;
                        blk_out[lane * 2 + 0] = pack8_linear_nibs(q0, sub);
                        blk_out[lane * 2 + 1] = pack8_linear_nibs(q1, sub);
                    }
                }
            }
        }
        return;
    }

    if (fmt == Sm75Format::Q8 && apply_fwht32) {
        uint16_t* meta16 = (uint16_t*)dst_meta;
        float tmp0[256], tmp1[256];
        auto deq_sb_q8 = [&](const uint8_t* rp, int sb, float* dst) {
            if (!rp) { std::memset(dst, 0, 256 * 4); return; }
            if (ggml_type == GGML_Q8_0) {
                for (int ib = 0; ib < 8; ++ib) dequant_q8_0(rp + ((size_t)sb * 8 + ib) * 34, dst + ib * 32);
            } else if (ggml_type == GGML_Q4_K) {
                dequant_q4_K(rp + (size_t)sb * 144, dst);
            } else if (ggml_type == GGML_Q5_K) {
                dequant_q5_K(rp + (size_t)sb * 176, dst);
            } else if (ggml_type == GGML_Q6_K) {
                dequant_q6_K(rp + (size_t)sb * 210, dst);
            } else if (ggml_type == GGML_IQ4_XS) {
                dequant_iq4_xs_sb(rp + (size_t)sb * 136, dst);
            } else if (ggml_type == GGML_BF16) {
                const uint16_t* p = (const uint16_t*)rp + (size_t)sb * 256;
                for (int i = 0; i < 256; ++i) dst[i] = bf16_to_fp32(p[i]);
            } else if (ggml_type == GGML_F32) {
                std::memcpy(dst, (const float*)rp + (size_t)sb * 256, 256 * 4);
            } else {
                std::memset(dst, 0, 256 * 4);
            }
        };
        auto quant32_q8 = [](const float* x, uint16_t& d_out, int8_t q_out[32]) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) { float a = std::fabs(x[j]); if (a > amax) amax = a; }
            float d = amax * (1.0f / 127.0f);
            d_out = fp32_to_fp16(d);
            float d_eff = fp16_to_fp32(d_out);
            float inv = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
            for (int j = 0; j < 32; ++j) {
                int qi = (int)std::lround(x[j] * inv);
                q_out[j] = (int8_t)std::clamp(qi, -127, 127);
            }
        };
        for (int t = 0; t < ntiles; ++t) {
            for (int sb = 0; sb < nsb256; ++sb) {
                for (int grp = 0; grp < 8; ++grp) {
                    int r0 = t * 16 + grp, r1 = t * 16 + 8 + grp;
                    deq_sb_q8(r0 < M ? row_ptr(r0) : nullptr, sb, tmp0);
                    deq_sb_q8(r1 < M ? row_ptr(r1) : nullptr, sb, tmp1);
                    for (int ib = 0; ib < 8; ++ib) {
                        fwht32_inplace(tmp0 + ib * 32);
                        fwht32_inplace(tmp1 + ib * 32);
                        uint16_t d0 = 0, d1 = 0;
                        int8_t q0[32]{}, q1[32]{};
                        if (r0 < M) quant32_q8(tmp0 + ib * 32, d0, q0);
                        if (r1 < M) quant32_q8(tmp1 + ib * 32, d1, q1);
                        size_t tb = (size_t)t * nblk32 + (size_t)sb * 8 + ib;
                        meta16[tb * 16 + 2 * grp + 0] = d0;
                        meta16[tb * 16 + 2 * grp + 1] = d1;
                        uint8_t* dst_blk = dst_qs + tb * 32 * 16;
                        for (int sub = 0; sub < 4; ++sub) {
                            int lane = grp * 4 + sub;
                            uint8_t* out = dst_blk + lane * 16;
                            std::memcpy(out + 0,  q0 + 4 * sub, 4);
                            std::memcpy(out + 4,  q0 + 16 + 4 * sub, 4);
                            std::memcpy(out + 8,  q1 + 4 * sub, 4);
                            std::memcpy(out + 12, q1 + 16 + 4 * sub, 4);
                        }
                    }
                }
            }
        }
        return;
    }

    if (fmt == Sm75Format::Q8 && ggml_type == GGML_Q8_0) {
        uint16_t* meta16 = (uint16_t*)dst_meta;
        for (int t = 0; t < ntiles; ++t) {
            for (int grp = 0; grp < 8; ++grp) {
                int r0 = t * 16 + grp;
                int r1 = t * 16 + 8 + grp;
                const uint8_t* p0 = (r0 < M) ? row_ptr(r0) : nullptr;
                const uint8_t* p1 = (r1 < M) ? row_ptr(r1) : nullptr;
                for (int b = 0; b < nblk32; ++b) {
                    size_t tb = (size_t)t * nblk32 + b;
                    pack_q8_tile_block(p0, p1, K, b,
                                       dst_qs + tb * 32 * 16,
                                       meta16 + tb * 16, grp);
                }
            }
        }
        return;
    }

    if (fmt == Sm75Format::IQ4XS && ggml_type == GGML_IQ4_XS) {
        Iq4xsMetaTile* meta = (Iq4xsMetaTile*)dst_meta;
        uint32_t* qs32 = (uint32_t*)dst_qs;
        for (int t = 0; t < ntiles; ++t) {
            for (int sb = 0; sb < nsb256; ++sb) {
                Iq4xsMetaTile& mt = meta[(size_t)t * nsb256 + sb];
                for (int grp = 0; grp < 8; ++grp) {
                    int r0 = t * 16 + grp;
                    int r1 = t * 16 + 8 + grp;
                    uint8_t q0[8][32]{}, q1[8][32]{};
                    uint16_t d0 = 0, d1 = 0;
                    int8_t ls0[8]{}, ls1[8]{};
                    if (r0 < M) extract_iq4_xs_row_sb(row_ptr(r0) + (size_t)sb * 136, d0, ls0, q0);
                    if (r1 < M) extract_iq4_xs_row_sb(row_ptr(r1) + (size_t)sb * 136, d1, ls1, q1);
                    mt.d0[grp] = d0;
                    mt.d1[grp] = d1;
                    std::memcpy(mt.ls0[grp], ls0, 8);
                    std::memcpy(mt.ls1[grp], ls1, 8);
                    for (int ib = 0; ib < 8; ++ib) {
                        size_t tb = (size_t)t * nblk32 + (size_t)sb * 8 + ib;
                        uint32_t* blk_out = qs32 + tb * 64; // 32 lanes x 2 uint32
                        for (int sub = 0; sub < 4; ++sub) {
                            int lane = grp * 4 + sub;
                            blk_out[lane * 2 + 0] = pack8_iq4_lut(q0[ib], sub);
                            blk_out[lane * 2 + 1] = pack8_iq4_lut(q1[ib], sub);
                        }
                    }
                }
            }
        }
        return;
    }

    if (fmt == Sm75Format::Q4K && ggml_type == GGML_Q4_K) {
        Q4kMetaTile* meta = (Q4kMetaTile*)dst_meta;
        uint32_t* qs32 = (uint32_t*)dst_qs;
        for (int t = 0; t < ntiles; ++t) {
            for (int sb = 0; sb < nsb256; ++sb) {
                Q4kMetaTile& mt = meta[(size_t)t * nsb256 + sb];
                for (int grp = 0; grp < 8; ++grp) {
                    int r0 = t * 16 + grp;
                    int r1 = t * 16 + 8 + grp;
                    uint8_t q0[8][32]{}, q1[8][32]{};
                    uint16_t d0 = 0, d1 = 0, dm0 = 0, dm1 = 0;
                    uint8_t sc0[8]{}, sc1[8]{}, m0[8]{}, m1[8]{};
                    if (r0 < M) extract_q4k_row_sb(row_ptr(r0) + (size_t)sb * 144, d0, dm0, sc0, m0, q0);
                    if (r1 < M) extract_q4k_row_sb(row_ptr(r1) + (size_t)sb * 144, d1, dm1, sc1, m1, q1);
                    mt.d0[grp] = d0; mt.d1[grp] = d1;
                    mt.dm0[grp] = dm0; mt.dm1[grp] = dm1;
                    std::memcpy(mt.sc0[grp], sc0, 8); std::memcpy(mt.sc1[grp], sc1, 8);
                    std::memcpy(mt.m0[grp], m0, 8);   std::memcpy(mt.m1[grp], m1, 8);
                    for (int ib = 0; ib < 8; ++ib) {
                        size_t tb = (size_t)t * nblk32 + (size_t)sb * 8 + ib;
                        uint32_t* blk_out = qs32 + tb * 64;
                        for (int sub = 0; sub < 4; ++sub) {
                            int lane = grp * 4 + sub;
                            blk_out[lane * 2 + 0] = pack8_linear_nibs(q0[ib], sub);
                            blk_out[lane * 2 + 1] = pack8_linear_nibs(q1[ib], sub);
                        }
                    }
                }
            }
        }
        return;
    }

    if (fmt == Sm75Format::Q5K && ggml_type == GGML_Q5_K) {
        Q4kMetaTile* meta = (Q4kMetaTile*)dst_meta;
        uint32_t* qs32 = (uint32_t*)dst_qs;
        uint16_t* qh16 = (uint16_t*)dst_qh;
        for (int t = 0; t < ntiles; ++t) {
            for (int sb = 0; sb < nsb256; ++sb) {
                Q4kMetaTile& mt = meta[(size_t)t * nsb256 + sb];
                for (int grp = 0; grp < 8; ++grp) {
                    int r0 = t * 16 + grp;
                    int r1 = t * 16 + 8 + grp;
                    uint8_t ql0[8][32]{}, ql1[8][32]{}, qh0[8][32]{}, qh1[8][32]{};
                    uint16_t d0 = 0, d1 = 0, dm0 = 0, dm1 = 0;
                    uint8_t sc0[8]{}, sc1[8]{}, m0[8]{}, m1[8]{};
                    if (r0 < M) extract_q5k_row_sb(row_ptr(r0) + (size_t)sb * 176, d0, dm0, sc0, m0, ql0, qh0);
                    if (r1 < M) extract_q5k_row_sb(row_ptr(r1) + (size_t)sb * 176, d1, dm1, sc1, m1, ql1, qh1);
                    mt.d0[grp] = d0; mt.d1[grp] = d1;
                    mt.dm0[grp] = dm0; mt.dm1[grp] = dm1;
                    std::memcpy(mt.sc0[grp], sc0, 8); std::memcpy(mt.sc1[grp], sc1, 8);
                    std::memcpy(mt.m0[grp], m0, 8);   std::memcpy(mt.m1[grp], m1, 8);
                    for (int ib = 0; ib < 8; ++ib) {
                        size_t tb = (size_t)t * nblk32 + (size_t)sb * 8 + ib;
                        uint32_t* blk_out = qs32 + tb * 64;
                        uint16_t* h_out = qh16 + tb * 32;
                        for (int sub = 0; sub < 4; ++sub) {
                            int lane = grp * 4 + sub;
                            blk_out[lane * 2 + 0] = pack8_linear_nibs(ql0[ib], sub);
                            blk_out[lane * 2 + 1] = pack8_linear_nibs(ql1[ib], sub);
                            // Pack 16 high bits into uint16:
                            // bits 0..3:  row0 lo16 (k=4*sub..+3)
                            // bits 4..7:  row0 hi16 (k=16+4*sub..+3)
                            // bits 8..11: row1 lo16
                            // bits 12..15:row1 hi16
                            uint16_t hb = 0;
                            int k0 = 4 * sub, k1 = 16 + 4 * sub;
                            for (int j = 0; j < 4; ++j) {
                                hb |= (uint16_t)((qh0[ib][k0 + j] & 1) << (j + 0));
                                hb |= (uint16_t)((qh0[ib][k1 + j] & 1) << (j + 4));
                                hb |= (uint16_t)((qh1[ib][k0 + j] & 1) << (j + 8));
                                hb |= (uint16_t)((qh1[ib][k1 + j] & 1) << (j + 12));
                            }
                            h_out[lane] = hb;
                        }
                    }
                }
            }
        }
        return;
    }

    if (fmt == Sm75Format::Q6K && ggml_type == GGML_Q6_K) {
        Q6kMetaTile* meta = (Q6kMetaTile*)dst_meta;
        uint32_t* qs32 = (uint32_t*)dst_qs;
        uint32_t* qh32 = (uint32_t*)dst_qh;
        for (int t = 0; t < ntiles; ++t) {
            for (int sb = 0; sb < nsb256; ++sb) {
                Q6kMetaTile& mt = meta[(size_t)t * nsb256 + sb];
                for (int grp = 0; grp < 8; ++grp) {
                    int r0 = t * 16 + grp;
                    int r1 = t * 16 + 8 + grp;
                    uint8_t ql0[8][32]{}, ql1[8][32]{}, qh0[8][32]{}, qh1[8][32]{};
                    uint16_t d0 = 0, d1 = 0;
                    int8_t sc0[16]{}, sc1[16]{};
                    if (r0 < M) extract_q6k_row_sb(row_ptr(r0) + (size_t)sb * 210, d0, sc0, ql0, qh0);
                    if (r1 < M) extract_q6k_row_sb(row_ptr(r1) + (size_t)sb * 210, d1, sc1, ql1, qh1);
                    mt.d0[grp] = d0; mt.d1[grp] = d1;
                    std::memcpy(mt.sc0[grp], sc0, 16);
                    std::memcpy(mt.sc1[grp], sc1, 16);
                    for (int ib = 0; ib < 8; ++ib) {
                        size_t tb = (size_t)t * nblk32 + (size_t)sb * 8 + ib;
                        uint32_t* blk_out = qs32 + tb * 64;
                        uint32_t* h_out = qh32 + tb * 32;
                        for (int sub = 0; sub < 4; ++sub) {
                            int lane = grp * 4 + sub;
                            blk_out[lane * 2 + 0] = pack8_linear_nibs(ql0[ib], sub);
                            blk_out[lane * 2 + 1] = pack8_linear_nibs(ql1[ib], sub);
                            // Pack 16 2-bit high values into uint32:
                            // byte 0..3 low-half? Even cleaner: 4x 2-bit per byte!
                            // bits  0..7 : row0 lo16 (4 x 2-bit)
                            // bits  8..15: row0 hi16 (4 x 2-bit)
                            // bits 16..23: row1 lo16 (4 x 2-bit)
                            // bits 24..31: row1 hi16 (4 x 2-bit)
                            uint32_t hb = 0;
                            int k0 = 4 * sub, k1 = 16 + 4 * sub;
                            for (int j = 0; j < 4; ++j) {
                                hb |= (uint32_t)(qh0[ib][k0 + j] & 3u) << (0  + 2 * j);
                                hb |= (uint32_t)(qh0[ib][k1 + j] & 3u) << (8  + 2 * j);
                                hb |= (uint32_t)(qh1[ib][k0 + j] & 3u) << (16 + 2 * j);
                                hb |= (uint32_t)(qh1[ib][k1 + j] & 3u) << (24 + 2 * j);
                            }
                            h_out[lane] = hb;
                        }
                    }
                }
            }
        }
        return;
    }

    // Lossless Bit-Plane Progressive Q6_K (3-bit MSB + 3-bit LSB + exact FP16 Cauchy-Schwarz e3_l2 norm!)
    // Parallelized across CPU threads for instant (~0.18 s) repacking of 248,320-row LM Head!
    if (fmt == Sm75Format::Q6K_BP && ggml_type == GGML_Q6_K) {
        Q6kMetaTile* meta = (Q6kMetaTile*)dst_meta;
        uint16_t* err_out = (uint16_t*)(dst_meta + (size_t)ntiles * nsb256 * sizeof(Q6kMetaTile));
        uint32_t* hi_u32  = (uint32_t*)dst_qs;
        uint32_t* lo_u32  = (uint32_t*)dst_qh;
        int nt = (ntiles >= 256) ? std::min(16, std::max(1, (int)std::thread::hardware_concurrency())) : 1;
        auto worker = [&](int t_begin, int t_end) {
            for (int t = t_begin; t < t_end; ++t) {
                double ss_row[16] = {};
                for (int sb = 0; sb < nsb256; ++sb) {
                    Q6kMetaTile& mt = meta[(size_t)t * nsb256 + sb];
                    for (int grp = 0; grp < 8; ++grp) {
                        int r0 = t * 16 + grp;
                        int r1 = t * 16 + 8 + grp;
                        uint8_t ql0[8][32]{}, ql1[8][32]{}, qh0[8][32]{}, qh1[8][32]{};
                        uint16_t d0 = 0, d1 = 0;
                        int8_t sc0[16]{}, sc1[16]{};
                        if (r0 < M) extract_q6k_row_sb(row_ptr(r0) + (size_t)sb * 210, d0, sc0, ql0, qh0);
                        if (r1 < M) extract_q6k_row_sb(row_ptr(r1) + (size_t)sb * 210, d1, sc1, ql1, qh1);
                        mt.d0[grp] = d0; mt.d1[grp] = d1;
                        std::memcpy(mt.sc0[grp], sc0, 16);
                        std::memcpy(mt.sc1[grp], sc1, 16);
                        float fd0 = 0.5f * fp16_to_fp32(d0);
                        float fd1 = 0.5f * fp16_to_fp32(d1);

                        for (int ib = 0; ib < 8; ++ib) {
                            uint8_t hi0[32], lo0[32], hi1[32], lo1[32];
                            float s0_lo = fd0 * (float)sc0[2 * ib + 0];
                            float s0_hi = fd0 * (float)sc0[2 * ib + 1];
                            float s1_lo = fd1 * (float)sc1[2 * ib + 0];
                            float s1_hi = fd1 * (float)sc1[2 * ib + 1];
                            for (int j = 0; j < 32; ++j) {
                                uint8_t qu0 = (uint8_t)((ql0[ib][j] & 15u) | ((qh0[ib][j] & 3u) << 4));
                                uint8_t qu1 = (uint8_t)((ql1[ib][j] & 15u) | ((qh1[ib][j] & 3u) << 4));
                                hi0[j] = qu0 >> 3; lo0[j] = qu0 & 7u;
                                hi1[j] = qu1 >> 3; lo1[j] = qu1 & 7u;
                                float e0 = ((j < 16) ? s0_lo : s0_hi) * (float)(2 * (int)lo0[j] - 7);
                                float e1 = ((j < 16) ? s1_lo : s1_hi) * (float)(2 * (int)lo1[j] - 7);
                                ss_row[grp]     += (double)e0 * (double)e0;
                                ss_row[8 + grp] += (double)e1 * (double)e1;
                            }
                            size_t tb = (size_t)t * nblk32 + (size_t)sb * 8 + ib;
                            uint32_t* hp32 = hi_u32 + tb * 48;
                            uint16_t* hp16 = (uint16_t*)(hp32 + 32);
                            uint32_t* lp32 = lo_u32 + tb * 48;
                            uint16_t* lp16 = (uint16_t*)(lp32 + 32);
                            for (int sub = 0; sub < 4; ++sub) {
                                int lane = grp * 4 + sub;
                                pack16_q3_lane(hi0, hi1, sub, hp32[lane], hp16[lane]);
                                pack16_q3_lane(lo0, lo1, sub, lp32[lane], lp16[lane]);
                            }
                        }
                    }
                }
                for (int r = 0; r < 16; ++r) {
                    int gr = t * 16 + r;
                    err_out[gr] = (gr < M) ? fp32_to_fp16((float)(1.005 * std::sqrt(ss_row[r]))) : 0;
                }
            }
        };
        if (nt == 1) {
            worker(0, ntiles);
        } else {
            std::vector<std::thread> ws;
            for (int ti = 0; ti < nt; ++ti) {
                int a = (int)((size_t)ntiles * ti / nt);
                int b = (int)((size_t)ntiles * (ti + 1) / nt);
                if (a < b) ws.emplace_back(worker, a, b);
            }
            for (auto& w : ws) w.join();
        }
        return;
    }

    // Optional W4A8 mode (force_w4=true on Q8_0/Q5_K/Q6_K dense tensors -> quantize to Q4K!)
    if (fmt == Sm75Format::Q4K) {
        Q4kMetaTile* meta = (Q4kMetaTile*)dst_meta;
        uint32_t* qs32 = (uint32_t*)dst_qs;
        std::vector<float> tmp0(256), tmp1(256);
        auto deq_sb = [&](const uint8_t* rp, int sb, float* dst) {
            if (!rp) { std::memset(dst, 0, 256 * 4); return; }
            if (ggml_type == GGML_Q8_0) {
                for (int ib = 0; ib < 8; ++ib) dequant_q8_0(rp + ((size_t)sb * 8 + ib) * 34, dst + ib * 32);
            } else if (ggml_type == GGML_Q5_K) {
                dequant_q5_K(rp + (size_t)sb * 176, dst);
            } else if (ggml_type == GGML_Q6_K) {
                dequant_q6_K(rp + (size_t)sb * 210, dst);
            } else if (ggml_type == GGML_BF16) {
                const uint16_t* p = (const uint16_t*)rp + (size_t)sb * 256;
                for (int i = 0; i < 256; ++i) dst[i] = bf16_to_fp32(p[i]);
            } else if (ggml_type == GGML_F32) {
                std::memcpy(dst, (const float*)rp + (size_t)sb * 256, 256 * 4);
            }
        };
        auto quant_sb_q4k = [&](const float* x, uint16_t& d_h, uint16_t& dm_h,
                                uint8_t sc[8], uint8_t m[8], uint8_t q[8][32]) {
            float scales[8], mins[8];
            float max_s = 0.0f, max_m = 0.0f;
            for (int ib = 0; ib < 8; ++ib) {
                float mn = x[ib * 32], mx = mn;
                for (int j = 1; j < 32; ++j) {
                    float v = x[ib * 32 + j];
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                if (mn > 0.0f) mn = 0.0f;
                scales[ib] = (mx - mn) / 15.0f;
                mins[ib] = -mn;
                if (scales[ib] > max_s) max_s = scales[ib];
                if (mins[ib] > max_m) max_m = mins[ib];
            }
            float d = max_s / 63.0f;
            float dm = max_m / 63.0f;
            d_h = fp32_to_fp16(d);
            dm_h = fp32_to_fp16(dm);
            float d_eff = fp16_to_fp32(d_h);
            float dm_eff = fp16_to_fp32(dm_h);
            for (int ib = 0; ib < 8; ++ib) {
                int s_i = d_eff > 0.0f ? (int)std::lround(scales[ib] / d_eff) : 0;
                int m_i = dm_eff > 0.0f ? (int)std::lround(mins[ib] / dm_eff) : 0;
                sc[ib] = (uint8_t)std::clamp(s_i, 0, 63);
                m[ib]  = (uint8_t)std::clamp(m_i, 0, 63);
                float dl = d_eff * sc[ib];
                float ml = dm_eff * m[ib];
                float inv = dl > 0.0f ? 1.0f / dl : 0.0f;
                for (int j = 0; j < 32; ++j) {
                    int qi = (int)std::lround((x[ib * 32 + j] + ml) * inv);
                    q[ib][j] = (uint8_t)std::clamp(qi, 0, 15);
                }
            }
        };
        for (int t = 0; t < ntiles; ++t) {
            for (int sb = 0; sb < nsb256; ++sb) {
                Q4kMetaTile& mt = meta[(size_t)t * nsb256 + sb];
                for (int grp = 0; grp < 8; ++grp) {
                    int r0 = t * 16 + grp, r1 = t * 16 + 8 + grp;
                    deq_sb(r0 < M ? row_ptr(r0) : nullptr, sb, tmp0.data());
                    deq_sb(r1 < M ? row_ptr(r1) : nullptr, sb, tmp1.data());
                    uint8_t q0[8][32]{}, q1[8][32]{};
                    quant_sb_q4k(tmp0.data(), mt.d0[grp], mt.dm0[grp], mt.sc0[grp], mt.m0[grp], q0);
                    quant_sb_q4k(tmp1.data(), mt.d1[grp], mt.dm1[grp], mt.sc1[grp], mt.m1[grp], q1);
                    for (int ib = 0; ib < 8; ++ib) {
                        size_t tb = (size_t)t * nblk32 + (size_t)sb * 8 + ib;
                        uint32_t* blk_out = qs32 + tb * 64;
                        for (int sub = 0; sub < 4; ++sub) {
                            int lane = grp * 4 + sub;
                            blk_out[lane * 2 + 0] = pack8_linear_nibs(q0[ib], sub);
                            blk_out[lane * 2 + 1] = pack8_linear_nibs(q1[ib], sub);
                        }
                    }
                }
            }
        }
        return;
    }

    // Optional IQ4_XS quantization mode (quant_mode=2 on Q8_0/Q5_K/Q6_K dense tensors -> 4.25 bpw SM75 IQ4XS!)
    if (fmt == Sm75Format::IQ4XS) {
        static constexpr int8_t kIQ[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10,
               1,   13,  25,  38,  53,  69,  89, 113
        };
        Iq4xsMetaTile* meta = (Iq4xsMetaTile*)dst_meta;
        uint32_t* qs32 = (uint32_t*)dst_qs;
        std::vector<float> tmp0(256), tmp1(256);
        auto deq_sb = [&](const uint8_t* rp, int sb, float* dst) {
            if (!rp) { std::memset(dst, 0, 256 * 4); return; }
            if (ggml_type == GGML_Q8_0) {
                for (int ib = 0; ib < 8; ++ib) dequant_q8_0(rp + ((size_t)sb * 8 + ib) * 34, dst + ib * 32);
            } else if (ggml_type == GGML_Q5_K) {
                dequant_q5_K(rp + (size_t)sb * 176, dst);
            } else if (ggml_type == GGML_Q6_K) {
                dequant_q6_K(rp + (size_t)sb * 210, dst);
            } else if (ggml_type == GGML_Q4_K) {
                dequant_q4_K(rp + (size_t)sb * 144, dst);
            } else if (ggml_type == GGML_BF16) {
                const uint16_t* p = (const uint16_t*)rp + (size_t)sb * 256;
                for (int i = 0; i < 256; ++i) dst[i] = bf16_to_fp32(p[i]);
            } else if (ggml_type == GGML_F32) {
                std::memcpy(dst, (const float*)rp + (size_t)sb * 256, 256 * 4);
            }
        };
        auto quant_sb_iq4xs = [&](const float* x, uint16_t& d_h, int8_t ls[8], uint8_t q[8][32]) {
            float scales[8];
            float max_s = 0.0f;
            for (int ib = 0; ib < 8; ++ib) {
                float mx_p = 0.0f, mx_n = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    float v = x[ib * 32 + j];
                    if (v > mx_p) mx_p = v;
                    if (-v > mx_n) mx_n = -v;
                }
                float s = std::max(mx_p / 113.0f, mx_n / 127.0f);
                scales[ib] = s;
                if (s > max_s) max_s = s;
            }
            float d = max_s / 127.0f;
            d_h = fp32_to_fp16(d);
            float d_eff = fp16_to_fp32(d_h);
            for (int ib = 0; ib < 8; ++ib) {
                int s_i = d_eff > 0.0f ? (int)std::lround(scales[ib] / d_eff) : 0;
                s_i = std::clamp(s_i, 0, 127);
                float dl = d_eff * (float)s_i;
                float inv = (dl > 0.0f) ? (1.0f / dl) : 0.0f;
                double num = 0.0, den = 0.0;
                for (int j = 0; j < 32; ++j) {
                    float u = x[ib * 32 + j] * inv;
                    int best_k = 0;
                    float best_err = std::fabs(u - (float)kIQ[0]);
                    for (int k = 1; k < 16; ++k) {
                        float err = std::fabs(u - (float)kIQ[k]);
                        if (err < best_err) { best_err = err; best_k = k; }
                    }
                    q[ib][j] = (uint8_t)best_k;
                    num += (double)x[ib * 32 + j] * (double)kIQ[best_k];
                    den += (double)kIQ[best_k] * (double)kIQ[best_k];
                }
                if (d_eff > 0.0f && den > 0.0) {
                    int s_opt = (int)std::lround((num / den) / d_eff);
                    ls[ib] = (int8_t)std::clamp(s_opt, -127, 127);
                } else {
                    ls[ib] = (int8_t)s_i;
                }
            }
        };
        for (int t = 0; t < ntiles; ++t) {
            for (int sb = 0; sb < nsb256; ++sb) {
                Iq4xsMetaTile& mt = meta[(size_t)t * nsb256 + sb];
                for (int grp = 0; grp < 8; ++grp) {
                    int r0 = t * 16 + grp, r1 = t * 16 + 8 + grp;
                    deq_sb(r0 < M ? row_ptr(r0) : nullptr, sb, tmp0.data());
                    deq_sb(r1 < M ? row_ptr(r1) : nullptr, sb, tmp1.data());
                    uint8_t q0[8][32]{}, q1[8][32]{};
                    quant_sb_iq4xs(tmp0.data(), mt.d0[grp], mt.ls0[grp], q0);
                    quant_sb_iq4xs(tmp1.data(), mt.d1[grp], mt.ls1[grp], q1);
                    for (int ib = 0; ib < 8; ++ib) {
                        size_t tb = (size_t)t * nblk32 + (size_t)sb * 8 + ib;
                        uint32_t* blk_out = qs32 + tb * 64;
                        for (int sub = 0; sub < 4; ++sub) {
                            int lane = grp * 4 + sub;
                            blk_out[lane * 2 + 0] = pack8_iq4_lut(q0[ib], sub);
                            blk_out[lane * 2 + 1] = pack8_iq4_lut(q1[ib], sub);
                        }
                    }
                }
            }
        }
        return;
    }

    // v6/v7/v8: SM75-Native IQ3_S (3.3125 bpw, optional Hessian imatrix OR online H_32 FWHT rotation!)
    if (fmt == Sm75Format::IQ3S) {
        static constexpr int8_t kIQ3[8] = { -124, -77, -44, -14, 14, 44, 77, 124 };
        Iq4xsMetaTile* meta = (Iq4xsMetaTile*)dst_meta;
        uint32_t* qs32 = (uint32_t*)dst_qs;
        float tmp0[256], tmp1[256];
        const float* h_eff = apply_fwht32 ? nullptr : h_diag; // H_32 equalizes intra-32 channel variances!
        float h_floor = 1.0f;
        if (h_eff) {
            double hsum = 0.0;
            for (int k = 0; k < K; ++k) hsum += (double)std::max(0.0f, h_eff[k]);
            float h_mean = (float)(hsum / std::max(1, K));
            h_floor = (h_mean > 0.0f) ? (0.05f * h_mean) : 1.0f;
        }
        auto deq_sb = [&](const uint8_t* rp, int sb, float* dst) {
            if (!rp) { std::memset(dst, 0, 256 * 4); return; }
            if (ggml_type == GGML_IQ4_XS) {
                dequant_iq4_xs_sb(rp + (size_t)sb * 136, dst);
            } else if (ggml_type == GGML_Q4_K) {
                dequant_q4_K(rp + (size_t)sb * 144, dst);
            } else if (ggml_type == GGML_Q8_0) {
                for (int ib = 0; ib < 8; ++ib) dequant_q8_0(rp + ((size_t)sb * 8 + ib) * 34, dst + ib * 32);
            } else if (ggml_type == GGML_Q5_K) {
                dequant_q5_K(rp + (size_t)sb * 176, dst);
            } else if (ggml_type == GGML_Q6_K) {
                dequant_q6_K(rp + (size_t)sb * 210, dst);
            } else if (ggml_type == GGML_BF16) {
                const uint16_t* p = (const uint16_t*)rp + (size_t)sb * 256;
                for (int i = 0; i < 256; ++i) dst[i] = bf16_to_fp32(p[i]);
            } else if (ggml_type == GGML_F32) {
                std::memcpy(dst, (const float*)rp + (size_t)sb * 256, 256 * 4);
            }
            if (apply_fwht32) {
                for (int ib = 0; ib < 8; ++ib) fwht32_inplace(dst + ib * 32);
            }
        };
        auto quant_sb_iq3s = [&](const float* x, int sb_k0, uint16_t& d_h, int8_t ls[8], uint8_t q[8][32]) {
            float scales[8];
            float max_s = 0.0f;
            const int n_it = (h_eff || apply_fwht32) ? 3 : 2;
            for (int ib = 0; ib < 8; ++ib) {
                const float* xb = x + ib * 32;
                const float* hb = h_eff ? (h_eff + sb_k0 + ib * 32) : nullptr;
                float ss = 0.0f, wsum = 0.0f, amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    float a = std::fabs(xb[j]);
                    float hj = hb ? std::max(hb[j], h_floor) : 1.0f;
                    ss += hj * a * a;
                    wsum += hj;
                    if (a > amax) amax = a;
                }
                if (amax == 0.0f) { scales[ib] = 0.0f; continue; }
                float s = std::max(std::sqrt(ss / std::max(wsum, 1e-12f)) * (1.0f / 57.621f), amax * (1.0f / 180.0f));
                for (int it = 0; it < n_it && s > 1e-12f; ++it) {
                    float inv = 1.0f / s;
                    float num = 0.0f, den = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        float u = xb[j] * inv;
                        float a = std::fabs(u);
                        int k = (a < 60.5f) ? ((a < 29.0f) ? 4 : 5) : ((a < 100.5f) ? 6 : 7);
                        if (u < 0.0f) k = 7 - k;
                        float c = (float)kIQ3[k];
                        float hj = hb ? std::max(hb[j], h_floor) : 1.0f;
                        num += hj * xb[j] * c;
                        den += hj * c * c;
                    }
                    if (den > 0.0f && num > 0.0f) s = num / den;
                }
                scales[ib] = s;
                if (s > max_s) max_s = s;
            }
            float d = max_s * (1.0f / 127.0f);
            d_h = fp32_to_fp16(d);
            float d_eff = fp16_to_fp32(d_h);
            for (int ib = 0; ib < 8; ++ib) {
                const float* xb = x + ib * 32;
                int s_i = (d_eff > 0.0f) ? (int)std::lround(scales[ib] / d_eff) : 0;
                s_i = std::clamp(s_i, 0, 127);
                ls[ib] = (int8_t)s_i;
                float dl = d_eff * (float)s_i;
                float inv = (dl > 0.0f) ? (1.0f / dl) : 0.0f;
                for (int j = 0; j < 32; ++j) {
                    float u = xb[j] * inv;
                    float a = std::fabs(u);
                    int k = (a < 60.5f) ? ((a < 29.0f) ? 4 : 5) : ((a < 100.5f) ? 6 : 7);
                    if (u < 0.0f) k = 7 - k;
                    q[ib][j] = (uint8_t)k;
                }
            }
        };
        for (int t = 0; t < ntiles; ++t) {
            for (int sb = 0; sb < nsb256; ++sb) {
                Iq4xsMetaTile& mt = meta[(size_t)t * nsb256 + sb];
                for (int grp = 0; grp < 8; ++grp) {
                    int r0 = t * 16 + grp, r1 = t * 16 + 8 + grp;
                    deq_sb(r0 < M ? row_ptr(r0) : nullptr, sb, tmp0);
                    deq_sb(r1 < M ? row_ptr(r1) : nullptr, sb, tmp1);
                    uint8_t q0[8][32]{}, q1[8][32]{};
                    quant_sb_iq3s(tmp0, sb * 256, mt.d0[grp], mt.ls0[grp], q0);
                    quant_sb_iq3s(tmp1, sb * 256, mt.d1[grp], mt.ls1[grp], q1);
                    for (int ib = 0; ib < 8; ++ib) {
                        size_t tb = (size_t)t * nblk32 + (size_t)sb * 8 + ib;
                        uint32_t* p32 = qs32 + tb * 48;
                        uint16_t* p16 = (uint16_t*)(p32 + 32);
                        for (int sub = 0; sub < 4; ++sub) {
                            int lane = grp * 4 + sub;
                            pack16_q3_lane(q0[ib], q1[ib], sub, p32[lane], p16[lane]);
                        }
                    }
                }
            }
        }
        return;
    }

    // v7/v8: SM75-Native Symmetric IQ2_S (2.3125 bpw, {-112,-34,+34,+112}, 1-insn PRMT, optional H_32 FWHT!)
    if (fmt == Sm75Format::IQ2S) {
        static constexpr int8_t kIQ2[4] = { -112, -34, 34, 112 };
        Iq4xsMetaTile* meta = (Iq4xsMetaTile*)dst_meta;
        uint32_t* qs32 = (uint32_t*)dst_qs;
        float tmp0[256], tmp1[256];
        const float* h_eff = apply_fwht32 ? nullptr : h_diag;
        float h_floor = 1.0f;
        if (h_eff) {
            double hsum = 0.0;
            for (int k = 0; k < K; ++k) hsum += (double)std::max(0.0f, h_eff[k]);
            float h_mean = (float)(hsum / std::max(1, K));
            h_floor = (h_mean > 0.0f) ? (0.05f * h_mean) : 1.0f;
        }
        auto deq_sb = [&](const uint8_t* rp, int sb, float* dst) {
            if (!rp) { std::memset(dst, 0, 256 * 4); return; }
            if (ggml_type == GGML_IQ4_XS) {
                dequant_iq4_xs_sb(rp + (size_t)sb * 136, dst);
            } else if (ggml_type == GGML_Q4_K) {
                dequant_q4_K(rp + (size_t)sb * 144, dst);
            } else if (ggml_type == GGML_Q8_0) {
                for (int ib = 0; ib < 8; ++ib) dequant_q8_0(rp + ((size_t)sb * 8 + ib) * 34, dst + ib * 32);
            } else if (ggml_type == GGML_Q5_K) {
                dequant_q5_K(rp + (size_t)sb * 176, dst);
            } else if (ggml_type == GGML_Q6_K) {
                dequant_q6_K(rp + (size_t)sb * 210, dst);
            } else if (ggml_type == GGML_BF16) {
                const uint16_t* p = (const uint16_t*)rp + (size_t)sb * 256;
                for (int i = 0; i < 256; ++i) dst[i] = bf16_to_fp32(p[i]);
            } else if (ggml_type == GGML_F32) {
                std::memcpy(dst, (const float*)rp + (size_t)sb * 256, 256 * 4);
            }
            if (apply_fwht32) {
                for (int ib = 0; ib < 8; ++ib) fwht32_inplace(dst + ib * 32);
            }
        };
        auto quant_sb_iq2s = [&](const float* x, int sb_k0, uint16_t& d_h, int8_t ls[8], uint8_t q[8][32]) {
            float scales[8];
            float max_s = 0.0f;
            const int n_it = apply_fwht32 ? 4 : 3;
            for (int ib = 0; ib < 8; ++ib) {
                const float* xb = x + ib * 32;
                const float* hb = h_eff ? (h_eff + sb_k0 + ib * 32) : nullptr;
                float ss = 0.0f, wsum = 0.0f, amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    float a = std::fabs(xb[j]);
                    float hj = hb ? std::max(hb[j], h_floor) : 1.0f;
                    ss += hj * a * a;
                    wsum += hj;
                    if (a > amax) amax = a;
                }
                if (amax == 0.0f) { scales[ib] = 0.0f; continue; }
                // Optimal 4-level Gaussian Lloyd-Max init + exact coordinate descent!
                float s = std::max(std::sqrt(ss / std::max(wsum, 1e-12f)) * (1.0f / 74.152f), amax * (1.0f / 160.0f));
                for (int it = 0; it < n_it && s > 1e-12f; ++it) {
                    float inv = 1.0f / s;
                    float num = 0.0f, den = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        float u = xb[j] * inv;
                        float a = std::fabs(u);
                        int k = (a < 73.0f) ? 2 : 3;
                        if (u < 0.0f) k = 3 - k;
                        float c = (float)kIQ2[k];
                        float hj = hb ? std::max(hb[j], h_floor) : 1.0f;
                        num += hj * xb[j] * c;
                        den += hj * c * c;
                    }
                    if (den > 0.0f && num > 0.0f) s = num / den;
                }
                scales[ib] = s;
                if (s > max_s) max_s = s;
            }
            float d = max_s * (1.0f / 127.0f);
            d_h = fp32_to_fp16(d);
            float d_eff = fp16_to_fp32(d_h);
            for (int ib = 0; ib < 8; ++ib) {
                const float* xb = x + ib * 32;
                int s_i = (d_eff > 0.0f) ? (int)std::lround(scales[ib] / d_eff) : 0;
                s_i = std::clamp(s_i, 0, 127);
                ls[ib] = (int8_t)s_i;
                float dl = d_eff * (float)s_i;
                float inv = (dl > 0.0f) ? (1.0f / dl) : 0.0f;
                for (int j = 0; j < 32; ++j) {
                    float u = xb[j] * inv;
                    float a = std::fabs(u);
                    int k = (a < 73.0f) ? 2 : 3;
                    if (u < 0.0f) k = 3 - k;
                    q[ib][j] = (uint8_t)k;
                }
            }
        };
        for (int t = 0; t < ntiles; ++t) {
            for (int sb = 0; sb < nsb256; ++sb) {
                Iq4xsMetaTile& mt = meta[(size_t)t * nsb256 + sb];
                for (int grp = 0; grp < 8; ++grp) {
                    int r0 = t * 16 + grp, r1 = t * 16 + 8 + grp;
                    deq_sb(r0 < M ? row_ptr(r0) : nullptr, sb, tmp0);
                    deq_sb(r1 < M ? row_ptr(r1) : nullptr, sb, tmp1);
                    uint8_t q0[8][32]{}, q1[8][32]{};
                    quant_sb_iq2s(tmp0, sb * 256, mt.d0[grp], mt.ls0[grp], q0);
                    quant_sb_iq2s(tmp1, sb * 256, mt.d1[grp], mt.ls1[grp], q1);
                    for (int ib = 0; ib < 8; ++ib) {
                        size_t tb = (size_t)t * nblk32 + (size_t)sb * 8 + ib;
                        uint32_t* blk_out = qs32 + tb * 32;
                        for (int sub = 0; sub < 4; ++sub) {
                            int lane = grp * 4 + sub;
                            uint32_t pk = 0;
                            for (int k = 0; k < 4; ++k) {
                                uint8_t bk = (uint8_t)((q0[ib][4 * sub + k] & 3u)
                                           | ((q0[ib][16 + 4 * sub + k] & 3u) << 2)
                                           | ((q1[ib][4 * sub + k] & 3u) << 4)
                                           | ((q1[ib][16 + 4 * sub + k] & 3u) << 6));
                                pk |= ((uint32_t)bk) << (8 * k);
                            }
                            blk_out[lane] = pk;
                        }
                    }
                }
            }
        }
        return;
    }

    // v6 Pillar 4: SM75-Native Q2_K (2.625 bpw, 4-level asymmetric LS refined!)
    if (fmt == Sm75Format::Q2K) {
        Q4kMetaTile* meta = (Q4kMetaTile*)dst_meta;
        uint32_t* qs32 = (uint32_t*)dst_qs;
        float tmp0[256], tmp1[256];
        auto deq_sb = [&](const uint8_t* rp, int sb, float* dst) {
            if (!rp) { std::memset(dst, 0, 256 * 4); return; }
            if (ggml_type == GGML_IQ4_XS) {
                dequant_iq4_xs_sb(rp + (size_t)sb * 136, dst);
            } else if (ggml_type == GGML_Q4_K) {
                dequant_q4_K(rp + (size_t)sb * 144, dst);
            } else if (ggml_type == GGML_Q8_0) {
                for (int ib = 0; ib < 8; ++ib) dequant_q8_0(rp + ((size_t)sb * 8 + ib) * 34, dst + ib * 32);
            } else if (ggml_type == GGML_Q5_K) {
                dequant_q5_K(rp + (size_t)sb * 176, dst);
            } else if (ggml_type == GGML_Q6_K) {
                dequant_q6_K(rp + (size_t)sb * 210, dst);
            } else if (ggml_type == GGML_BF16) {
                const uint16_t* p = (const uint16_t*)rp + (size_t)sb * 256;
                for (int i = 0; i < 256; ++i) dst[i] = bf16_to_fp32(p[i]);
            } else if (ggml_type == GGML_F32) {
                std::memcpy(dst, (const float*)rp + (size_t)sb * 256, 256 * 4);
            }
        };
        auto quant_sb_q2k = [&](const float* x, uint16_t& d_h, uint16_t& dm_h,
                                uint8_t sc[8], uint8_t m[8], uint8_t q[8][32]) {
            float scales[8], mins[8];
            float max_s = 0.0f, max_m = 0.0f;
            for (int ib = 0; ib < 8; ++ib) {
                const float* xb = x + ib * 32;
                float mn = xb[0], mx = mn;
                for (int j = 1; j < 32; ++j) {
                    if (xb[j] < mn) mn = xb[j];
                    if (xb[j] > mx) mx = xb[j];
                }
                if (mn > 0.0f) mn = 0.0f;
                float a = (mx - mn) * (1.0f / 3.0f);
                float b = -mn;
                for (int it = 0; it < 2 && a > 1e-12f; ++it) {
                    float sq = 0.0f, sq2 = 0.0f, sx = 0.0f, sxq = 0.0f;
                    float inv = 1.0f / a;
                    for (int j = 0; j < 32; ++j) {
                        int qi = std::clamp((int)std::lround((xb[j] + b) * inv), 0, 3);
                        sq += (float)qi; sq2 += (float)(qi * qi); sx += xb[j]; sxq += xb[j] * (float)qi;
                    }
                    float det = 32.0f * sq2 - sq * sq;
                    if (det > 1e-4f) {
                        float na = (32.0f * sxq - sq * sx) / det;
                        float nb = -(sx - na * sq) * (1.0f / 32.0f);
                        if (na > 0.0f && nb >= 0.0f) { a = na; b = nb; }
                    }
                }
                scales[ib] = a; mins[ib] = b;
                if (a > max_s) max_s = a;
                if (b > max_m) max_m = b;
            }
            float d = max_s * (1.0f / 63.0f), dm = max_m * (1.0f / 63.0f);
            d_h = fp32_to_fp16(d); dm_h = fp32_to_fp16(dm);
            float d_eff = fp16_to_fp32(d_h), dm_eff = fp16_to_fp32(dm_h);
            for (int ib = 0; ib < 8; ++ib) {
                int s_i = d_eff > 0.0f ? (int)std::lround(scales[ib] / d_eff) : 0;
                int m_i = dm_eff > 0.0f ? (int)std::lround(mins[ib] / dm_eff) : 0;
                sc[ib] = (uint8_t)std::clamp(s_i, 0, 63);
                m[ib]  = (uint8_t)std::clamp(m_i, 0, 63);
                float dl = d_eff * sc[ib], ml = dm_eff * m[ib];
                float inv = dl > 0.0f ? 1.0f / dl : 0.0f;
                for (int j = 0; j < 32; ++j) {
                    int qi = (int)std::lround((x[ib * 32 + j] + ml) * inv);
                    q[ib][j] = (uint8_t)std::clamp(qi, 0, 3);
                }
            }
        };
        for (int t = 0; t < ntiles; ++t) {
            for (int sb = 0; sb < nsb256; ++sb) {
                Q4kMetaTile& mt = meta[(size_t)t * nsb256 + sb];
                for (int grp = 0; grp < 8; ++grp) {
                    int r0 = t * 16 + grp, r1 = t * 16 + 8 + grp;
                    deq_sb(r0 < M ? row_ptr(r0) : nullptr, sb, tmp0);
                    deq_sb(r1 < M ? row_ptr(r1) : nullptr, sb, tmp1);
                    uint8_t q0[8][32]{}, q1[8][32]{};
                    quant_sb_q2k(tmp0, mt.d0[grp], mt.dm0[grp], mt.sc0[grp], mt.m0[grp], q0);
                    quant_sb_q2k(tmp1, mt.d1[grp], mt.dm1[grp], mt.sc1[grp], mt.m1[grp], q1);
                    for (int ib = 0; ib < 8; ++ib) {
                        size_t tb = (size_t)t * nblk32 + (size_t)sb * 8 + ib;
                        uint32_t* blk_out = qs32 + tb * 32;
                        for (int sub = 0; sub < 4; ++sub) {
                            int lane = grp * 4 + sub;
                            uint32_t pk = 0;
                            for (int k = 0; k < 4; ++k) {
                                uint8_t bk = (uint8_t)((q0[ib][4 * sub + k] & 3u)
                                           | ((q0[ib][16 + 4 * sub + k] & 3u) << 2)
                                           | ((q1[ib][4 * sub + k] & 3u) << 4)
                                           | ((q1[ib][16 + 4 * sub + k] & 3u) << 6));
                                pk |= ((uint32_t)bk) << (8 * k);
                            }
                            blk_out[lane] = pk;
                        }
                    }
                }
            }
        }
        return;
    }

    throw std::runtime_error("Unsupported repack combination");
}

static size_t ggml_row_bytes(uint32_t ggml_type, int K) {
    switch (ggml_type) {
        case GGML_F32:    return (size_t)K * 4;
        case GGML_F16:    return (size_t)K * 2;
        case GGML_BF16:   return (size_t)K * 2;
        case 2 /* GGML_Q4_0 */: return (size_t)(K / 32) * 18;
        case GGML_Q8_0:   return (size_t)(K / 32) * 34;
        case GGML_Q4_K:   return (size_t)(K / 256) * 144;
        case GGML_Q5_K:   return (size_t)(K / 256) * 176;
        case GGML_Q6_K:   return (size_t)(K / 256) * 210;
        case GGML_IQ4_XS: return (size_t)(K / 256) * 136;
        default:          throw std::runtime_error("Unsupported ggml_type in row_bytes");
    }
}

static Sm75Format choose_format(uint32_t ggml_type, bool force_fp16, int quant_mode) {
    if (force_fp16) return Sm75Format::FP16;
    if (quant_mode == 1) return Sm75Format::Q4K;
    if (quant_mode == 2) return Sm75Format::IQ4XS;
    if (quant_mode == 3 && ggml_type == GGML_Q6_K) return Sm75Format::Q6K_BP;
    if (quant_mode == 4) return Sm75Format::IQ3S;
    if (quant_mode == 5) return Sm75Format::Q2K;
    if (quant_mode == 6) return Sm75Format::Q8;
    switch (ggml_type) {
        case 2 /* GGML_Q4_0 */: return Sm75Format::Q4_0;
        case GGML_Q8_0:   return Sm75Format::Q8;
        case GGML_Q4_K:   return Sm75Format::Q4K;
        case GGML_IQ4_XS: return Sm75Format::IQ4XS;
        case GGML_Q5_K:   return Sm75Format::Q5K;
        case GGML_Q6_K:   return Sm75Format::Q6K;
        case GGML_F32:
        case GGML_F16:
        case GGML_BF16:   return Sm75Format::FP16;
        default:          throw std::runtime_error("Unsupported ggml_type for SM75 repack");
    }
}

void repack_ggml_to_sm75(uint32_t ggml_type, const uint8_t* src, int M, int K,
                         RepackedMatrixHost& out, bool force_fp16, int quant_mode, bool apply_fwht32) {
    out.fmt = choose_format(ggml_type, force_fp16, quant_mode);
    out.M = M;
    out.M_pad = ceil16(M);
    out.K = K;
    size_t total = sm75_matrix_bytes(out.fmt, M, K, &out.qs_bytes, &out.qh_off, &out.qh_bytes,
                                     &out.meta_off, &out.meta_bytes);
    out.blob.assign(total, 0);
    size_t rb = ggml_row_bytes(ggml_type, K);
    repack_impl(ggml_type, [&](int r) { return src + (size_t)r * rb; }, M, K, out.blob.data(), out.fmt, nullptr, apply_fwht32);
}

void repack_ggml_concat_to_sm75(uint32_t ggml_type, const std::vector<const uint8_t*>& srcs,
                                const std::vector<int>& Ms, int K,
                                RepackedMatrixHost& out, int quant_mode, bool apply_fwht32) {
    int M_tot = 0;
    for (int m : Ms) M_tot += m;
    out.fmt = choose_format(ggml_type, false, quant_mode);
    out.M = M_tot;
    out.M_pad = ceil16(M_tot);
    out.K = K;
    size_t total = sm75_matrix_bytes(out.fmt, M_tot, K, &out.qs_bytes, &out.qh_off, &out.qh_bytes,
                                     &out.meta_off, &out.meta_bytes);
    out.blob.assign(total, 0);
    size_t rb = ggml_row_bytes(ggml_type, K);
    repack_impl(ggml_type, [&](int r) -> const uint8_t* {
        int acc = 0;
        for (size_t i = 0; i < Ms.size(); ++i) {
            if (r < acc + Ms[i]) return srcs[i] + (size_t)(r - acc) * rb;
            acc += Ms[i];
        }
        return nullptr;
    }, M_tot, K, out.blob.data(), out.fmt, nullptr, apply_fwht32);
}

void repack_ggml_into(uint32_t ggml_type, const uint8_t* src, int M, int K,
                      uint8_t* dst_blob, Sm75Format expected_fmt, const float* h_diag, bool apply_fwht32) {
    size_t rb = ggml_row_bytes(ggml_type, K);
    repack_impl(ggml_type, [&](int r) { return src + (size_t)r * rb; }, M, K, dst_blob, expected_fmt, h_diag, apply_fwht32);
}

void repack_expert_gu_into(uint32_t ggml_type, const uint8_t* src_gate, const uint8_t* src_up,
                           int I, int D, uint8_t* dst_blob, Sm75Format expected_fmt, const float* h_diag,
                           bool apply_fwht32) {
    size_t rb = ggml_row_bytes(ggml_type, D);
    repack_impl(ggml_type, [&](int r) -> const uint8_t* {
        return (r < I) ? (src_gate + (size_t)r * rb) : (src_up + (size_t)(r - I) * rb);
    }, 2 * I, D, dst_blob, expected_fmt, h_diag, apply_fwht32);
}

void repack_ggml_slices_q4k_mt(uint32_t ggml_type, const std::vector<const uint8_t*>& srcs,
                               const std::vector<int>& Ms, int K,
                               RepackedMatrixHost& out, int nthreads) {
    int M_tot = 0;
    for (int m : Ms) M_tot += m;
    out.fmt = Sm75Format::Q4K;
    out.M = M_tot;
    out.M_pad = ceil16(M_tot);
    out.K = K;
    size_t total = sm75_matrix_bytes(out.fmt, M_tot, K, &out.qs_bytes, &out.qh_off, &out.qh_bytes,
                                     &out.meta_off, &out.meta_bytes);
    out.blob.assign(total, 0);

    size_t rb = ggml_row_bytes(ggml_type, K);
    auto row_ptr = [&](int r) -> const uint8_t* {
        int acc = 0;
        for (size_t i = 0; i < Ms.size(); ++i) {
            if (r < acc + Ms[i]) return srcs[i] + (size_t)(r - acc) * rb;
            acc += Ms[i];
        }
        return nullptr;
    };

    const int ntiles = out.M_pad / 16;
    const int nblk32 = K / 32;
    const int nsb256 = K / 256;
    uint32_t* qs32 = (uint32_t*)out.blob.data();
    Q4kMetaTile* meta = (Q4kMetaTile*)(out.blob.data() + out.meta_off);

    int nt = std::max(1, std::min(nthreads, ntiles));
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (int wi = 0; wi < nt; ++wi) {
        workers.emplace_back([&, wi]() {
            float tmp0[256], tmp1[256];
            auto deq_sb = [&](const uint8_t* rp, int sb, float* dst) {
                if (!rp) { std::memset(dst, 0, 256 * 4); return; }
                if (ggml_type == GGML_Q6_K) dequant_q6_K(rp + (size_t)sb * 210, dst);
                else if (ggml_type == GGML_Q8_0) {
                    for (int ib = 0; ib < 8; ++ib) dequant_q8_0(rp + ((size_t)sb * 8 + ib) * 34, dst + ib * 32);
                } else if (ggml_type == GGML_Q4_K) dequant_q4_K(rp + (size_t)sb * 144, dst);
                else if (ggml_type == GGML_Q5_K) dequant_q5_K(rp + (size_t)sb * 176, dst);
                else if (ggml_type == GGML_F32) std::memcpy(dst, (const float*)rp + (size_t)sb * 256, 256 * 4);
                else std::memset(dst, 0, 256 * 4);
            };
            auto quant_sb_q4k = [&](const float* x, uint16_t& d_h, uint16_t& dm_h,
                                    uint8_t sc[8], uint8_t m[8], uint8_t q[8][32]) {
                float scales[8], mins[8];
                float max_s = 0.0f, max_m = 0.0f;
                for (int ib = 0; ib < 8; ++ib) {
                    float mn = x[ib * 32], mx = mn;
                    for (int j = 1; j < 32; ++j) {
                        float v = x[ib * 32 + j];
                        if (v < mn) mn = v;
                        if (v > mx) mx = v;
                    }
                    if (mn > 0.0f) mn = 0.0f;
                    scales[ib] = (mx - mn) / 15.0f;
                    mins[ib] = -mn;
                    if (scales[ib] > max_s) max_s = scales[ib];
                    if (mins[ib] > max_m) max_m = mins[ib];
                }
                float d = max_s / 63.0f, dm = max_m / 63.0f;
                d_h = fp32_to_fp16(d); dm_h = fp32_to_fp16(dm);
                float d_eff = fp16_to_fp32(d_h), dm_eff = fp16_to_fp32(dm_h);
                for (int ib = 0; ib < 8; ++ib) {
                    int s_i = d_eff > 0.0f ? (int)std::lround(scales[ib] / d_eff) : 0;
                    int m_i = dm_eff > 0.0f ? (int)std::lround(mins[ib] / dm_eff) : 0;
                    sc[ib] = (uint8_t)std::clamp(s_i, 0, 63);
                    m[ib]  = (uint8_t)std::clamp(m_i, 0, 63);
                    float dl = d_eff * sc[ib], ml = dm_eff * m[ib];
                    float inv = dl > 0.0f ? 1.0f / dl : 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        int qi = (int)std::lround((x[ib * 32 + j] + ml) * inv);
                        q[ib][j] = (uint8_t)std::clamp(qi, 0, 15);
                    }
                }
            };
            int t0 = (ntiles * wi) / nt;
            int t1 = (ntiles * (wi + 1)) / nt;
            for (int t = t0; t < t1; ++t) {
                for (int sb = 0; sb < nsb256; ++sb) {
                    Q4kMetaTile& mt = meta[(size_t)t * nsb256 + sb];
                    for (int grp = 0; grp < 8; ++grp) {
                        int r0 = t * 16 + grp, r1 = t * 16 + 8 + grp;
                        deq_sb(r0 < M_tot ? row_ptr(r0) : nullptr, sb, tmp0);
                        deq_sb(r1 < M_tot ? row_ptr(r1) : nullptr, sb, tmp1);
                        uint8_t q0[8][32]{}, q1[8][32]{};
                        quant_sb_q4k(tmp0, mt.d0[grp], mt.dm0[grp], mt.sc0[grp], mt.m0[grp], q0);
                        quant_sb_q4k(tmp1, mt.d1[grp], mt.dm1[grp], mt.sc1[grp], mt.m1[grp], q1);
                        for (int ib = 0; ib < 8; ++ib) {
                            size_t tb = (size_t)t * nblk32 + (size_t)sb * 8 + ib;
                            uint32_t* blk_out = qs32 + tb * 64;
                            for (int sub = 0; sub < 4; ++sub) {
                                int lane = grp * 4 + sub;
                                blk_out[lane * 2 + 0] = pack8_linear_nibs(q0[ib], sub);
                                blk_out[lane * 2 + 1] = pack8_linear_nibs(q1[ib], sub);
                            }
                        }
                    }
                }
            }
        });
    }
    for (auto& w : workers) w.join();
}

void repack_ggml_slices_q2k_mt(uint32_t ggml_type, const std::vector<const uint8_t*>& srcs,
                               const std::vector<int>& Ms, int K,
                               RepackedMatrixHost& out, int nthreads) {
    int M_tot = 0;
    for (int m : Ms) M_tot += m;
    out.fmt = Sm75Format::Q2K;
    out.M = M_tot;
    out.M_pad = ceil16(M_tot);
    out.K = K;
    size_t total = sm75_matrix_bytes(out.fmt, M_tot, K, &out.qs_bytes, &out.qh_off, &out.qh_bytes,
                                     &out.meta_off, &out.meta_bytes);
    out.blob.assign(total, 0);

    size_t rb = ggml_row_bytes(ggml_type, K);
    auto row_ptr = [&](int r) -> const uint8_t* {
        int acc = 0;
        for (size_t i = 0; i < Ms.size(); ++i) {
            if (r < acc + Ms[i]) return srcs[i] + (size_t)(r - acc) * rb;
            acc += Ms[i];
        }
        return nullptr;
    };

    const int ntiles = out.M_pad / 16;
    const int nblk32 = K / 32;
    const int nsb256 = K / 256;
    uint32_t* qs32 = (uint32_t*)out.blob.data();
    Q4kMetaTile* meta = (Q4kMetaTile*)(out.blob.data() + out.meta_off);

    int nt = std::max(1, std::min(nthreads, ntiles));
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (int wi = 0; wi < nt; ++wi) {
        workers.emplace_back([&, wi]() {
            float tmp0[256], tmp1[256];
            auto deq_sb = [&](const uint8_t* rp, int sb, float* dst) {
                if (!rp) { std::memset(dst, 0, 256 * 4); return; }
                if (ggml_type == GGML_Q6_K) dequant_q6_K(rp + (size_t)sb * 210, dst);
                else if (ggml_type == GGML_Q8_0) {
                    for (int ib = 0; ib < 8; ++ib) dequant_q8_0(rp + ((size_t)sb * 8 + ib) * 34, dst + ib * 32);
                } else if (ggml_type == GGML_Q4_K) dequant_q4_K(rp + (size_t)sb * 144, dst);
                else if (ggml_type == GGML_Q5_K) dequant_q5_K(rp + (size_t)sb * 176, dst);
                else if (ggml_type == GGML_F32) std::memcpy(dst, (const float*)rp + (size_t)sb * 256, 256 * 4);
                else std::memset(dst, 0, 256 * 4);
            };
            auto quant_sb_q2k = [&](const float* x, uint16_t& d_h, uint16_t& dm_h,
                                    uint8_t sc[8], uint8_t m[8], uint8_t q[8][32]) {
                float scales[8], mins[8];
                float max_s = 0.0f, max_m = 0.0f;
                for (int ib = 0; ib < 8; ++ib) {
                    const float* xb = x + ib * 32;
                    float mn = xb[0], mx = mn;
                    for (int j = 1; j < 32; ++j) {
                        if (xb[j] < mn) mn = xb[j];
                        if (xb[j] > mx) mx = xb[j];
                    }
                    if (mn > 0.0f) mn = 0.0f;
                    float a = (mx - mn) / 3.0f;
                    float b = -mn;
                    // 2-step alternating LS refinement over {0, 1, 2, 3} -> sharpens Top-16 recall!
                    for (int it = 0; it < 2 && a > 1e-12f; ++it) {
                        double sq = 0.0, sq2 = 0.0, sx = 0.0, sxq = 0.0;
                        float inv = 1.0f / a;
                        for (int j = 0; j < 32; ++j) {
                            int qi = std::clamp((int)std::lround((xb[j] + b) * inv), 0, 3);
                            sq += qi; sq2 += qi * qi; sx += xb[j]; sxq += xb[j] * qi;
                        }
                        double det = 32.0 * sq2 - sq * sq;
                        if (det > 1e-6) {
                            float na = (float)((32.0 * sxq - sq * sx) / det);
                            float nb = (float)(-(sx - na * sq) / 32.0);
                            if (na > 0.0f && nb >= 0.0f) { a = na; b = nb; }
                        }
                    }
                    scales[ib] = a; mins[ib] = b;
                    if (a > max_s) max_s = a;
                    if (b > max_m) max_m = b;
                }
                float d = max_s / 63.0f, dm = max_m / 63.0f;
                d_h = fp32_to_fp16(d); dm_h = fp32_to_fp16(dm);
                float d_eff = fp16_to_fp32(d_h), dm_eff = fp16_to_fp32(dm_h);
                for (int ib = 0; ib < 8; ++ib) {
                    int s_i = d_eff > 0.0f ? (int)std::lround(scales[ib] / d_eff) : 0;
                    int m_i = dm_eff > 0.0f ? (int)std::lround(mins[ib] / dm_eff) : 0;
                    sc[ib] = (uint8_t)std::clamp(s_i, 0, 63);
                    m[ib]  = (uint8_t)std::clamp(m_i, 0, 63);
                    float dl = d_eff * sc[ib], ml = dm_eff * m[ib];
                    float inv = dl > 0.0f ? 1.0f / dl : 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        int qi = (int)std::lround((x[ib * 32 + j] + ml) * inv);
                        q[ib][j] = (uint8_t)std::clamp(qi, 0, 3);
                    }
                }
            };
            int t0 = (ntiles * wi) / nt;
            int t1 = (ntiles * (wi + 1)) / nt;
            for (int t = t0; t < t1; ++t) {
                for (int sb = 0; sb < nsb256; ++sb) {
                    Q4kMetaTile& mt = meta[(size_t)t * nsb256 + sb];
                    for (int grp = 0; grp < 8; ++grp) {
                        int r0 = t * 16 + grp, r1 = t * 16 + 8 + grp;
                        deq_sb(r0 < M_tot ? row_ptr(r0) : nullptr, sb, tmp0);
                        deq_sb(r1 < M_tot ? row_ptr(r1) : nullptr, sb, tmp1);
                        uint8_t q0[8][32]{}, q1[8][32]{};
                        quant_sb_q2k(tmp0, mt.d0[grp], mt.dm0[grp], mt.sc0[grp], mt.m0[grp], q0);
                        quant_sb_q2k(tmp1, mt.d1[grp], mt.dm1[grp], mt.sc1[grp], mt.m1[grp], q1);
                        for (int ib = 0; ib < 8; ++ib) {
                            size_t tb = (size_t)t * nblk32 + (size_t)sb * 8 + ib;
                            uint32_t* blk_out = qs32 + tb * 32;
                            for (int sub = 0; sub < 4; ++sub) {
                                int lane = grp * 4 + sub;
                                uint32_t pk = 0;
                                for (int k = 0; k < 4; ++k) {
                                    uint8_t bk = (uint8_t)((q0[ib][4 * sub + k] & 3u)
                                               | ((q0[ib][16 + 4 * sub + k] & 3u) << 2)
                                               | ((q1[ib][4 * sub + k] & 3u) << 4)
                                               | ((q1[ib][16 + 4 * sub + k] & 3u) << 6));
                                    pk |= ((uint32_t)bk) << (8 * k);
                                }
                                blk_out[lane] = pk;
                            }
                        }
                    }
                }
            }
        });
    }
    for (auto& w : workers) w.join();
}

void repack_ggml_slices_iq3s_mt(uint32_t ggml_type, const std::vector<const uint8_t*>& srcs,
                                const std::vector<int>& Ms, int K,
                                RepackedMatrixHost& out, int nthreads) {
    int M_tot = 0;
    for (int m : Ms) M_tot += m;
    out.fmt = Sm75Format::IQ3S;
    out.M = M_tot;
    out.M_pad = ceil16(M_tot);
    out.K = K;
    size_t total = sm75_matrix_bytes(out.fmt, M_tot, K, &out.qs_bytes, &out.qh_off, &out.qh_bytes,
                                     &out.meta_off, &out.meta_bytes);
    out.blob.assign(total, 0);

    size_t rb = ggml_row_bytes(ggml_type, K);
    auto row_ptr = [&](int r) -> const uint8_t* {
        int acc = 0;
        for (size_t i = 0; i < Ms.size(); ++i) {
            if (r < acc + Ms[i]) return srcs[i] + (size_t)(r - acc) * rb;
            acc += Ms[i];
        }
        return nullptr;
    };

    const int ntiles = out.M_pad / 16;
    const int nblk32 = K / 32;
    const int nsb256 = K / 256;
    uint32_t* qs32 = (uint32_t*)out.blob.data();
    Iq4xsMetaTile* meta = (Iq4xsMetaTile*)(out.blob.data() + out.meta_off);

    int nt = std::max(1, std::min(nthreads, ntiles));
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (int wi = 0; wi < nt; ++wi) {
        workers.emplace_back([&, wi]() {
            static constexpr int8_t kIQ3[8] = { -124, -77, -44, -14, 14, 44, 77, 124 };
            float tmp0[256], tmp1[256];
            auto deq_sb = [&](const uint8_t* rp, int sb, float* dst) {
                if (!rp) { std::memset(dst, 0, 256 * 4); return; }
                if (ggml_type == GGML_Q6_K) dequant_q6_K(rp + (size_t)sb * 210, dst);
                else if (ggml_type == GGML_Q8_0) {
                    for (int ib = 0; ib < 8; ++ib) dequant_q8_0(rp + ((size_t)sb * 8 + ib) * 34, dst + ib * 32);
                } else if (ggml_type == GGML_Q4_K) dequant_q4_K(rp + (size_t)sb * 144, dst);
                else if (ggml_type == GGML_Q5_K) dequant_q5_K(rp + (size_t)sb * 176, dst);
                else if (ggml_type == GGML_F32) std::memcpy(dst, (const float*)rp + (size_t)sb * 256, 256 * 4);
                else std::memset(dst, 0, 256 * 4);
            };
            auto quant_sb_iq3s = [&](const float* x, uint16_t& d_h, int8_t ls[8], uint8_t q[8][32]) {
                float scales[8];
                float max_s = 0.0f;
                for (int ib = 0; ib < 8; ++ib) {
                    const float* xb = x + ib * 32;
                    float ss = 0.0f, amax = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        float a = std::fabs(xb[j]);
                        ss += a * a;
                        if (a > amax) amax = a;
                    }
                    if (amax == 0.0f) { scales[ib] = 0.0f; continue; }
                    float s = std::max(std::sqrt(ss * (1.0f / 32.0f)) * (1.0f / 57.621f), amax * (1.0f / 180.0f));
                    for (int it = 0; it < 2 && s > 1e-12f; ++it) {
                        float inv = 1.0f / s;
                        float num = 0.0f, den = 0.0f;
                        for (int j = 0; j < 32; ++j) {
                            float u = xb[j] * inv;
                            float a = std::fabs(u);
                            int k = (a < 60.5f) ? ((a < 29.0f) ? 4 : 5) : ((a < 100.5f) ? 6 : 7);
                            if (u < 0.0f) k = 7 - k;
                            float c = (float)kIQ3[k];
                            num += xb[j] * c;
                            den += c * c;
                        }
                        if (den > 0.0f && num > 0.0f) s = num / den;
                    }
                    scales[ib] = s;
                    if (s > max_s) max_s = s;
                }
                float d = max_s * (1.0f / 127.0f);
                d_h = fp32_to_fp16(d);
                float d_eff = fp16_to_fp32(d_h);
                for (int ib = 0; ib < 8; ++ib) {
                    const float* xb = x + ib * 32;
                    int s_i = (d_eff > 0.0f) ? (int)std::lround(scales[ib] / d_eff) : 0;
                    s_i = std::clamp(s_i, 0, 127);
                    ls[ib] = (int8_t)s_i;
                    float dl = d_eff * (float)s_i;
                    float inv = (dl > 0.0f) ? (1.0f / dl) : 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        float u = xb[j] * inv;
                        float a = std::fabs(u);
                        int k = (a < 60.5f) ? ((a < 29.0f) ? 4 : 5) : ((a < 100.5f) ? 6 : 7);
                        if (u < 0.0f) k = 7 - k;
                        q[ib][j] = (uint8_t)k;
                    }
                }
            };
            int t0 = (ntiles * wi) / nt;
            int t1 = (ntiles * (wi + 1)) / nt;
            for (int t = t0; t < t1; ++t) {
                for (int sb = 0; sb < nsb256; ++sb) {
                    Iq4xsMetaTile& mt = meta[(size_t)t * nsb256 + sb];
                    for (int grp = 0; grp < 8; ++grp) {
                        int r0 = t * 16 + grp, r1 = t * 16 + 8 + grp;
                        deq_sb(r0 < M_tot ? row_ptr(r0) : nullptr, sb, tmp0);
                        deq_sb(r1 < M_tot ? row_ptr(r1) : nullptr, sb, tmp1);
                        uint8_t q0[8][32]{}, q1[8][32]{};
                        quant_sb_iq3s(tmp0, mt.d0[grp], mt.ls0[grp], q0);
                        quant_sb_iq3s(tmp1, mt.d1[grp], mt.ls1[grp], q1);
                        for (int ib = 0; ib < 8; ++ib) {
                            size_t tb = (size_t)t * nblk32 + (size_t)sb * 8 + ib;
                            uint32_t* p32 = qs32 + tb * 48;
                            uint16_t* p16 = (uint16_t*)(p32 + 32);
                            for (int sub = 0; sub < 4; ++sub) {
                                int lane = grp * 4 + sub;
                                pack16_q3_lane(q0[ib], q1[ib], sub, p32[lane], p16[lane]);
                            }
                        }
                    }
                }
            }
        });
    }
    for (auto& w : workers) w.join();
}

void repack_ggml_slices_iq2s_mt(uint32_t ggml_type, const std::vector<const uint8_t*>& srcs,
                                const std::vector<int>& Ms, int K,
                                RepackedMatrixHost& out, int nthreads) {
    int M_tot = 0;
    for (int m : Ms) M_tot += m;
    out.fmt = Sm75Format::IQ2S;
    out.M = M_tot;
    out.M_pad = ceil16(M_tot);
    out.K = K;
    size_t total = sm75_matrix_bytes(out.fmt, M_tot, K, &out.qs_bytes, &out.qh_off, &out.qh_bytes,
                                     &out.meta_off, &out.meta_bytes);
    out.blob.assign(total, 0);

    size_t rb = ggml_row_bytes(ggml_type, K);
    auto row_ptr = [&](int r) -> const uint8_t* {
        int acc = 0;
        for (size_t i = 0; i < Ms.size(); ++i) {
            if (r < acc + Ms[i]) return srcs[i] + (size_t)(r - acc) * rb;
            acc += Ms[i];
        }
        return nullptr;
    };

    const int ntiles = out.M_pad / 16;
    const int nblk32 = K / 32;
    const int nsb256 = K / 256;
    uint32_t* qs32 = (uint32_t*)out.blob.data();
    Iq4xsMetaTile* meta = (Iq4xsMetaTile*)(out.blob.data() + out.meta_off);

    int nt = std::max(1, std::min(nthreads, ntiles));
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (int wi = 0; wi < nt; ++wi) {
        workers.emplace_back([&, wi]() {
            static constexpr int8_t kIQ2[4] = { -112, -34, 34, 112 };
            float tmp0[256], tmp1[256];
            auto deq_sb = [&](const uint8_t* rp, int sb, float* dst) {
                if (!rp) { std::memset(dst, 0, 256 * 4); return; }
                if (ggml_type == GGML_Q6_K) dequant_q6_K(rp + (size_t)sb * 210, dst);
                else if (ggml_type == GGML_Q8_0) {
                    for (int ib = 0; ib < 8; ++ib) dequant_q8_0(rp + ((size_t)sb * 8 + ib) * 34, dst + ib * 32);
                } else if (ggml_type == GGML_Q4_K) dequant_q4_K(rp + (size_t)sb * 144, dst);
                else if (ggml_type == GGML_Q5_K) dequant_q5_K(rp + (size_t)sb * 176, dst);
                else if (ggml_type == GGML_F32) std::memcpy(dst, (const float*)rp + (size_t)sb * 256, 256 * 4);
                else std::memset(dst, 0, 256 * 4);
            };
            auto quant_sb_iq2s = [&](const float* x, uint16_t& d_h, int8_t ls[8], uint8_t q[8][32]) {
                float scales[8];
                float max_s = 0.0f;
                for (int ib = 0; ib < 8; ++ib) {
                    const float* xb = x + ib * 32;
                    float ss = 0.0f, amax = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        float a = std::fabs(xb[j]);
                        ss += a * a;
                        if (a > amax) amax = a;
                    }
                    if (amax == 0.0f) { scales[ib] = 0.0f; continue; }
                    float s = std::max(std::sqrt(ss * (1.0f / 32.0f)) * (1.0f / 74.152f), amax * (1.0f / 160.0f));
                    for (int it = 0; it < 3 && s > 1e-12f; ++it) {
                        float inv = 1.0f / s;
                        float num = 0.0f, den = 0.0f;
                        for (int j = 0; j < 32; ++j) {
                            float u = xb[j] * inv;
                            float a = std::fabs(u);
                            int k = (a < 73.0f) ? 2 : 3;
                            if (u < 0.0f) k = 3 - k;
                            float c = (float)kIQ2[k];
                            num += xb[j] * c;
                            den += c * c;
                        }
                        if (den > 0.0f && num > 0.0f) s = num / den;
                    }
                    scales[ib] = s;
                    if (s > max_s) max_s = s;
                }
                float d = max_s * (1.0f / 127.0f);
                d_h = fp32_to_fp16(d);
                float d_eff = fp16_to_fp32(d_h);
                for (int ib = 0; ib < 8; ++ib) {
                    const float* xb = x + ib * 32;
                    int s_i = (d_eff > 0.0f) ? (int)std::lround(scales[ib] / d_eff) : 0;
                    s_i = std::clamp(s_i, 0, 127);
                    ls[ib] = (int8_t)s_i;
                    float dl = d_eff * (float)s_i;
                    float inv = (dl > 0.0f) ? (1.0f / dl) : 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        float u = xb[j] * inv;
                        float a = std::fabs(u);
                        int k = (a < 73.0f) ? 2 : 3;
                        if (u < 0.0f) k = 3 - k;
                        q[ib][j] = (uint8_t)k;
                    }
                }
            };
            int t0 = (ntiles * wi) / nt;
            int t1 = (ntiles * (wi + 1)) / nt;
            for (int t = t0; t < t1; ++t) {
                for (int sb = 0; sb < nsb256; ++sb) {
                    Iq4xsMetaTile& mt = meta[(size_t)t * nsb256 + sb];
                    for (int grp = 0; grp < 8; ++grp) {
                        int r0 = t * 16 + grp, r1 = t * 16 + 8 + grp;
                        deq_sb(r0 < M_tot ? row_ptr(r0) : nullptr, sb, tmp0);
                        deq_sb(r1 < M_tot ? row_ptr(r1) : nullptr, sb, tmp1);
                        uint8_t q0[8][32]{}, q1[8][32]{};
                        quant_sb_iq2s(tmp0, mt.d0[grp], mt.ls0[grp], q0);
                        quant_sb_iq2s(tmp1, mt.d1[grp], mt.ls1[grp], q1);
                        for (int ib = 0; ib < 8; ++ib) {
                            size_t tb = (size_t)t * nblk32 + (size_t)sb * 8 + ib;
                            uint32_t* blk_out = qs32 + tb * 32;
                            for (int sub = 0; sub < 4; ++sub) {
                                int lane = grp * 4 + sub;
                                uint32_t pk = 0;
                                for (int k = 0; k < 4; ++k) {
                                    uint8_t bk = (uint8_t)((q0[ib][4 * sub + k] & 3u)
                                               | ((q0[ib][16 + 4 * sub + k] & 3u) << 2)
                                               | ((q1[ib][4 * sub + k] & 3u) << 4)
                                               | ((q1[ib][16 + 4 * sub + k] & 3u) << 6));
                                    pk |= ((uint32_t)bk << (8 * k));
                                }
                                blk_out[lane] = pk;
                            }
                        }
                    }
                }
            }
        });
    }
    for (auto& w : workers) w.join();
}

} // namespace q4sm75
