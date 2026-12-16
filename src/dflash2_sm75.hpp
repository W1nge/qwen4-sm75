#pragma once

#include "sm75_gemm.cuh"
#include "ple_ram.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace q4sm75 {

// ============================================================================
// Ultra-Fast SM75 INT8 Tensor Core DFlash2 Parallel Block-Diffusion Drafter
//
// Reads DF2P v1 pack (qwen4-dflash2-q4-selector.pack, ~222 MiB), repacks ALL
// Q4_0/Q8_0 weights into SM75 m8n8k16.s8 tiles (fusing Q+K+V and Gate+Up!),
// shares the target's Q6_K LM Head (0.78 ms for 7 draft rows!), and captures
// per-n_ctx CUDA Graphs -> ~1.5-2.0 ms total per 7-token draft round!
// ============================================================================
struct Dflash2TreeCands {
    int32_t alt_tok[5]     = {}; // 2nd..6th distinct root candidates at depth 1
    float   alt_prob[5]    = {}; // softmax probs of alt_tok[0..4]
    int32_t alt0_next[3]   = {}; // depth-2, depth-3, depth-4 continuations of alt_tok[0]
    float   alt0_prob[3]   = {}; // conditional probs of alt0_next[0..2]
    int32_t alt1_next[2]   = {}; // depth-2, depth-3 continuations of alt_tok[1]
    float   alt1_prob[2]   = {}; // conditional probs of alt1_next[0..1]
    int32_t alt2_next[2]   = {}; // depth-2, depth-3 continuations of alt_tok[2]
    float   alt2_prob[2]   = {}; // conditional probs of alt2_next[0..1]
    int32_t alt3_next      = 0;  // depth-2 continuation of alt_tok[3]
    float   alt3_prob      = 0.f;// conditional prob of alt3_next
    // v10 Pillar 2C: Top-4 ranked mid-chain pivot forks (each parent = win[piv_depth[p]], piv_depth[p] in 1..6!)
    int32_t piv_depth[4]      = {}; // main-chain 1-based parent index (0 = none)
    int32_t piv_tok[4]        = {}; // alternative token at depth piv_depth[p]+1
    float   piv_prob[4]       = {}; // conditional prob of piv_tok[p] given main[0..piv_depth[p]-1]
    int32_t piv_next[4][2]    = {}; // up to 2 continuations conditioned on piv_tok[p]
    float   piv_next_prob[4][2] = {};
};

struct Df2Top16 {
    int32_t tok[7][16]    = {};
    float   val[7][16]    = {};
    float   sel_sc[7][16] = {};
};

struct Df2RingSnapshot {
    bool valid = false;
    int32_t epoch = 0;
    std::vector<uint8_t> kv_bytes; // 5 layers * 2 (K+V) * NKV * kRing * HD * sizeof(half) (~10.08 MiB)
    std::vector<int64_t> ring_tag; // kRing (16.5 KiB)
    size_t mem_bytes() const { return kv_bytes.size() + ring_tag.size() * sizeof(int64_t); }
};

class Dflash2Sm75 {
public:
    static constexpr int kRows   = 8;     // 1 anchor + 7 mask tokens
    static constexpr int kDrafts = 7;
    static constexpr int kOutMax = 48;    // [0..6] main, [7..11] alt0..4, [12..19] alt cont, [20..35] 4x mid-chain pivots!
    static constexpr int kRing   = 2064;  // sliding window 2048 + slack
    static constexpr int kTopK   = 16;

    Dflash2Sm75() = default;
    ~Dflash2Sm75();
    Dflash2Sm75(const Dflash2Sm75&) = delete;
    Dflash2Sm75& operator=(const Dflash2Sm75&) = delete;

    // Load DF2P pack, repack to SM75 TC tiles, bind shared target LM Head (or build fast multilingual draft head!) & RAM embeddings
    // draft_head_bits: 1 = IQ2_S (2.06bpw, 77MiB@152k), 2 = Q2K (97MiB@152k), 3 = IQ3S (123MiB@152k), 4 = Q4K (172MiB@152k), 6 = Shared 248k Q6K
    // draft_vocab_mode: 152 (99.92% EN+ZH), 96 (65.5k EN + 30.6k ZH), 64 (45k EN + 20.4k ZH), 248 (full shared)
    bool init(const std::string& pack_path,
              const Sm75Matrix& target_lm_head,
              const TokenEmbedRam& embed_ram,
              cudaStream_t stream,
              std::string& err,
              const std::string& trunk_gguf = "",
              int draft_head_bits = 4,
              int draft_vocab_mode = 152);

    void destroy();
    void reset();
    bool save_ring_snapshot(Df2RingSnapshot& out) const;
    bool restore_ring_snapshot(const Df2RingSnapshot& in);

    // Ingest n_ctx target taps d_taps_packed [n_ctx, 5 * 2048] at positions pos0..pos0+n_ctx-1 into KV ring
    // (used during prefill chunks and when suffix/cursor skips DFlash2 block drafting!)
    bool ingest_context(const float* d_taps_packed, int n_ctx, int pos0);
    bool warmup_ctx_graphs(const float* d_taps_packed);

    // Combined context-update (n_ctx newly committed taps at ctx_pos0..ctx_pos0+n_ctx-1)
    // + 5-layer DFlash2 block forward at anchor_pos..anchor_pos+7 + shared LM Head + Top16 + Selector!
    // Outputs 7 draft tokens in out_toks[0..6] and their confidences in out_probs[0..6].
    // Uses captured CUDA Graph per n_ctx in [0..16]!
    bool draft_round(const float* d_taps_packed, int n_ctx, int ctx_pos0,
                     int32_t anchor_tok, int anchor_pos,
                     int32_t out_toks[kDrafts], float out_probs[kDrafts],
                     double* out_ms = nullptr, Dflash2TreeCands* out_tree = nullptr,
                     Df2Top16* out_top16 = nullptr);

    // Choose how many draft tokens to verify (in [1..cap-1]) using confidence threshold
    static int select_draft_len(const float probs[kDrafts], int max_cap, float conf_thresh) {
        int lim = std::min(kDrafts, std::max(1, max_cap - 1));
        if (conf_thresh <= 0.0f) return lim;
        int n = 0;
        for (int i = 0; i < lim; ++i) {
            if (i > 0 && probs[i] < conf_thresh) break;
            ++n;
        }
        return std::max(1, n);
    }

    int mask_token() const { return mask_token_; }
    bool is_ready() const { return ready_; }
    void profile_stages(const float* d_taps_packed, int n_ctx, int anchor_pos);

private:
    struct LayerW {
        Sm75Matrix akp;       // [512, 2048]
        Sm75Matrix qkv;       // [2560, 2048] fused Q(2048) + K(256) + V(256)
        Sm75Matrix kv;        // [512, 2048]  sub-view / fused K+V for context update!
        Sm75Matrix o_proj;    // [2048, 2048]
        Sm75Matrix mkp;       // [512, 2048]
        Sm75Matrix gu;        // [12288, 2048] fused gate(6144) + up(6144)
        Sm75Matrix down;      // [2048, 6144]
        float* d_base_a   = nullptr; // [4 * 2048]
        float* d_base_m   = nullptr; // [4 * 2048]
        float* d_in_ln    = nullptr; // [2048]
        float* d_post_ln  = nullptr; // [2048]
        float* d_q_norm   = nullptr; // [128]
        float* d_k_norm   = nullptr; // [128]
    };

    bool record_context_ops(const float* d_taps_packed, int n_ctx, cudaStream_t st);
    bool record_block_ops(cudaStream_t st);
    bool ensure_graph(int n_ctx, const float* d_taps_packed);
    bool ensure_ctx_graph(int n_ctx, const float* d_taps_packed);

    bool ready_ = false;
    int N_ = 2048, L_ = 5, NH_ = 16, NKV_ = 2, HD_ = 128, I_ = 6144;
    int window_ = 2048, group_ = 16, rank_ = 256, mask_token_ = 248077, vocab_ = 248320;
    int n_taps_ = 5;
    float theta_ = 1e7f, eps_ = 1e-6f;
    bool cb_is_q4_ = true;

    const Sm75Matrix* lm_head_ = nullptr;
    Sm75Matrix draft_lm_head_;
    uint8_t* d_draft_lm_slab_ = nullptr;
    int draft_vocab_ = 248320;
    int draft_en_cnt_ = 0;      // 0 = full 248k (no remap), else Slice 0 count [0..draft_en_cnt_)
    int draft_cjk_start_ = 0;   // Slice 1 start ID (e.g., 95744 for Core-64k/96k)
    int draft_cjk_cnt_ = 0;     // Slice 1 count (0 for Core-152k)
    bool core_152k_ = false;
    const TokenEmbedRam* embed_ram_ = nullptr;
    cudaStream_t s_ = nullptr;

    // GPU slabs
    uint8_t* d_weight_slab_ = nullptr;
    uint8_t* d_f32_slab_    = nullptr;
    uint8_t* d_cb_slab_     = nullptr;
    uint8_t* d_scratch_     = nullptr;

    Sm75Matrix fc_w_;        // [2048, 10240]
    Sm75Matrix all_kv_w_;    // [5*512=2560, 2048] all 5 layers K+V batched!
    Sm75Matrix sel_proj_w_;  // [256, 2048]
    float* d_hidden_norm_ = nullptr;
    float* d_final_norm_  = nullptr;
    uint8_t* d_pred_cb_   = nullptr;
    uint8_t* d_succ_cb_   = nullptr;
    LayerW layers_[5];

    // Ring KV caches (5 layers x [NKV=2, kRing=2064, HD=128] FP16 -> 2x less BW & VRAM!)
    half* d_kring_[5] = {};
    half* d_vring_[5] = {};
    int64_t* d_ring_tag_ = nullptr; // [kRing]

    // Precomputed constant mask embedding [2048] (uploaded once at init!)
    float* d_mask_emb_ = nullptr;
    float* d_anchor_emb_ = nullptr;  // [2048]
    double* d_rope_inv_ = nullptr;   // [64] precomputed RoPE inv freqs

    // Scratch buffers
    float* d_fcy_ = nullptr;      // [16, 2048]
    float* d_hctx_ = nullptr;     // [16, 2048]
    float* d_ctx_kv_ = nullptr;   // [16, 512]
    float* d_h_ = nullptr;        // [8, 2048]
    float* d_xn_ = nullptr;       // [8, 2048]
    float* d_dyn_ = nullptr;      // [8, 512]
    float* d_qkv_ = nullptr;      // [8, 2560]
    half*  d_qn_ = nullptr;       // [8, 2048] direct FP16 (pre-scaled)!
    half*  d_kblk_ = nullptr;     // [8, 256] direct FP16
    half*  d_vblk_ = nullptr;     // [8, 256] direct FP16
    float* d_ao_ = nullptr;       // [8, 2048]
    float* d_o_ = nullptr;        // [8, 2048]
    float* d_ss_part_ = nullptr;  // [8, 128] partial sum-of-squares for 64-block RMSNorm+Quant
    float* d_gu_ = nullptr;       // [8, 12288]
    float* d_mlp_ = nullptr;      // [8, 2048]
    float* d_fn_ = nullptr;       // [8, 2048]
    float* d_hsel_ = nullptr;     // [7, 256]
    float* d_logits_ = nullptr;   // [7, 248320]
    float* d_part_ = nullptr;     // FlashDecoding attention partials
    float* d_top_cval_ = nullptr; // [7, 64, 16]
    int32_t* d_top_cidx_ = nullptr;
    float* d_top_val_ = nullptr;  // [7, 16]
    int32_t* d_top_tok_ = nullptr;// [7, 16]
    float* d_sel_sc_ = nullptr;   // [7, 16] bigram-conditioned selector scores!
    float* d_split_ = nullptr;     // [16, 16, 8192]
    float* d_split_dyn_ = nullptr; // [16, 8, 512] dedicated Split-K buffer for akp/mkp!

    // Device metadata (updated via 1 tiny async H2D before graph launch!)
    // [0]: ctx_pos0, [1]: anchor_pos, [2]: anchor_tok, [3]: epoch
    int32_t* d_meta_ = nullptr;
    int32_t* d_out_tok_ = nullptr;  // [7]
    float*   d_out_prob_ = nullptr; // [7]

    QuantAct qa_tap_, qa_ctx_, qa_blk_, qa_i_;

    // Pinned host staging
    float*    h_anchor_emb_  = nullptr; // [2048]
    int32_t*  h_meta_        = nullptr; // [16]
    int32_t*  h_out_tok_     = nullptr; // [kOutMax]
    float*    h_out_prob_    = nullptr; // [kOutMax]
    Df2Top16* h_top16_pin_   = nullptr; // V20.3: pinned staging eliminates 3x WDDM sync D2H stalls!

    int32_t epoch_ = 1;
    int32_t h_meta_slot_ = 0;
    int32_t h_meta_inflight_ = 0;
    const float* captured_taps_ptr_ = nullptr;
    const float* captured_ctx_taps_ptr_ = nullptr;
    cudaGraphExec_t graphs_[17] = {};     // n_ctx in 0..16 (ctx + block)
    cudaGraphExec_t ctx_graphs_[17] = {}; // n_ctx in 1..16 (ctx-only async graph!)
};

} // namespace q4sm75
