#pragma once

#include "gguf.hpp"
#include "sm75_types.hpp"
#include "sm75_gemm.cuh"
#include "qwen4_ops.cuh"
#include "ple_ram.hpp"
#include "cpu_moe.hpp"
#include "tiered_kv.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace q4sm75 {

struct EngineConfig {
    std::string trunk_gguf;
    std::string ple_gguf;
    int max_ctx = 4096;
    bool ple_in_ram = true;
    bool w4a8_dense = false;  // legacy extreme mode: sets dense_qmode=1, w4_hc=true, w4_lm=true
    int  dense_qmode = 0;     // 0=lossless, 1=Q4K (4.5bpw), 2=IQ4XS (4.25bpw) on insensitive dense projections
    bool w4_hc = false;       // quantize HC attn/ffn down+up to Q4K (protected by default!)
    bool w4_lm = false;       // quantize LM head to Q4K (protected by default!)
    bool gdn_fp16 = false;    // scaled FP16 (x16) GDN recurrent state (halves 125.8 MB state traffic!)
    bool core_lm_head = false;// zero-copy Core-152k Target LM head (0..151935 + 248040..248103, exact Q6_K/Q4K!)
    bool lm_bp = false;       // experimental Bit-Plane Q6_K LM Head (off by default: outlier ||x||_2 limits prune)
    std::string cache_dir;    // v6/v7: persistent .sm75cache directory (28s -> ~4s warm load!)
    std::string moe_imatrix;  // v7 Pillar 5: path to self-calibrated .imat file (Hessian + expert importance!)
    float hot_frac = 0.30f;   // v7 Pillar 5: fraction of hot experts kept at IQ3S in mixed-precision MoE (0..1)
    bool moe_fwht = false;    // v8 Pillar 3: online H_32 Walsh-Hadamard rotation on MoE GU+DN (destroys outliers for IQ2_S!)
    int  moe_edge_n = 4;      // v8 Pillar 3: protected 4-bit edge layers at each end (default 4 -> L0..3, L36..39)
    int  moe_qmode = 0;       // 0=Lossless(IQ4XS/Q4K), 1=IQ3S(mid36), 2=Q2K-GU+IQ3S-DN(mid32), 3=Q2K(mid32),
                              // 4=Hot/Cold IQ3S/IQ2S(mid32), 5=IQ2S-GU+IQ3S-DN(mid32), 6=Hot/Cold-GU+IQ3S-DN(mid32)
    int  moe_topk = 8;        // active MoE routed experts per token (4..8, default 8 = lossless)
    int  moe_topk_mid = 0;    // v6 Pillar 5: middle-layer (L6..33) adaptive Top-K (0=same as moe_topk, e.g. 5 for 7->5->7!)
    float moe_drop_w = 0.0f;  // optional per-token min normalized weight cutoff for ranks 4..top_k-1 (0=off)
    bool use_graphs = true;
    int max_spec_T = 8;       // captured verify widths 1..max_spec_T (up to 16)
    int prefill_chunk = 0;   // 0=auto: 816 on 68-SM TU102 (1.000 wave), 1296 on 108-SM GA100/A100 (1.000 wave)!
    int coop_hc_mode = 5;     // Odyssey Canto I: 0=off, 1=v1 T1..3, 2=v1 T1..16, 3=v1 T4..16, 5=v2-512t T1..3 + L1-cached T>=4 (optimal!)
    int commit_mode = 2;      // v7 Pillar 3c: 0=async s_sh_, 1=high/low priority streams, 2=serial on s_ (fastest!)
    int kv_qmode = 0;         // v7 Pillar 4: QSA KV cache format: 0=FP16 (lossless), 1=Q8_0 (-47%), 2=Q4_0 asym (-69%)
    int qsa_sparse_k = -1;    // v11: -1=auto (101 when max_ctx>=131072 && kv_qmode==1 or tiered, else 0), 0=dense exact, >0=base K_top
    int qsa_sparse_max = 478; // v10 Pillar 3B: Entropy-Adaptive Quest max K_top ceiling (up to 478 distant blocks = 30.6K active tok!)
    bool qsa_sparse_adapt = true; // v10 Pillar 3B: Zero-extra-DRAM query peak-sharpness adaptive K_top expansion!
    int cold_exp_ram_pct = 0; // v9 Track I: pin coldest pct% of MoE experts in host RAM (0=100% GPU, e.g. 15-18 frees 2.5-3.0 GiB with 0 weight loss!)
    bool cpu_cold_moe = true; // v9.5 Track I: execute cold RAM experts on 8 pinned P-cores via AVX-VNNI in parallel with GPU hot experts!
    bool global_cold_exp = true; // v10 Pillar 0A: allocate cold experts globally across all 40 layers (-20~26% cold routing mass for free!)
    bool wy_gdn = true;          // v10 Pillar 1A: Chunkwise Parallel WY Gated DeltaNet (C=64, HMMA.1688.F32) in prefill!
    int  tiered_kv = -1;         // v10 Pillar 3A: 512K-1M Tiered Host-RAM Q8_0 KV Pool (-1=auto when max_ctx>=131072 && kv_qmode==1, 0=off, 1=on)
    int  tiered_kv_slots = 548;  // v10 Pillar 3A: Fixed GPU Hot KV Pool slots (2 sink + 34 local ring + 512 dist LRU / 2x256 prefill = 367.2 MiB!)
    int  pf_sparse_k = 0;        // v10 Pillar 3D: Track II Block-Sparse Quest Prefill K (0=100% exact Track I streaming prefill, >0 e.g. 220=sparse!)
    int  ram_budget_gb = 25;     // v10 Pillar 3C: Unified 32 GiB Host-RAM Coordinator budget (GiB)

    // V20 Pillar III: Auto-VRAM & Hardware Tier Planner (12 GB -> 80 GB zero-config OOM guard)
    bool auto_vram = true;       // auto-tune cold experts / KV / IQ3S when VRAM < 19.5 GiB (disable with --no-auto-vram)
    float vram_cap_gb = 0.0f;    // optional virtual VRAM cap (GiB) for simulating 12/16 GB GPUs locally (0 = disabled)
    bool prefer_lossless = false;// on 12 GB GPUs, keep UD-IQ4_XS Lossless + heavier CPU cold offload instead of IQ3_S
    std::string exe_dir;         // directory of executable (for auto-locating qwen4_v10.imat / qwen4_v7.imat)
    bool user_set_kv = false;
    bool user_set_ctx = false;
    bool user_set_cold = false;
    bool user_set_mode = false;
    bool user_set_ple_ram = false;

    int layer_topk(int l) const {
        return (moe_topk_mid > 0 && l >= 6 && l <= 33) ? moe_topk_mid : moe_topk;
    }
};

struct HcLayerWeights {
    float* d_norm = nullptr; // [8192]
    Sm75Matrix down_inj;     // [260, 8192] (or [256, 8192] for output_hc)
    Sm75Matrix up;           // [8192, 256]
};

struct LayerWeights {
    bool is_qsa = false;
    int  gdn_idx = -1; // 0..29 for GDN layers
    int  qsa_idx = -1; // 0..9 for QSA layers

    HcLayerWeights hc_attn;
    HcLayerWeights hc_ffn;

    // GDN weights (when !is_qsa)
    Sm75Matrix gdn_qkvz;        // [12288, 2048] Q5_K
    Sm75Matrix gdn_ab;          // [64, 2048] Q8
    Sm75Matrix gdn_out;         // [2048, 4096] Q8
    float* d_conv_w  = nullptr; // [8192, 4]
    float* d_dt_bias = nullptr; // [32]
    float* d_ssm_a   = nullptr; // [32]
    float* d_ssm_norm = nullptr;// [128]

    // QSA weights (when is_qsa)
    Sm75Matrix qsa_qkv;         // [9216, 2048] Q8
    Sm75Matrix qsa_out;         // [2048, 4096] Q8
    float* d_q_norm = nullptr;  // [256]
    float* d_k_norm = nullptr;  // [256]

    // MoE weights (ALL 40 layers, 100% GPU resident!)
    Sm75Matrix router_sh;       // [257, 2048] FP16 (256 router + 1 shexp scalar gate)
    Sm75Matrix shexp_gu;        // [1024, 2048] Q8
    Sm75Matrix shexp_dn;        // [2048, 512] Q8
    uint8_t* d_exp_gu_slab = nullptr; // 256 experts (uniform stride or per-expert d_exp_gu_off!)
    uint8_t* d_exp_dn_slab = nullptr; // 256 experts (uniform stride or per-expert d_exp_dn_off!)
    uint64_t* d_exp_gu_off = nullptr; // [256] per-expert byte offset for MIXED_IQ3_IQ2 (nullptr if uniform)
    uint8_t*  d_exp_gu_fmt = nullptr; // [256] 0=IQ3S, 1=IQ2S for MIXED_IQ3_IQ2 (nullptr if uniform)
    uint64_t* d_exp_dn_off = nullptr; // [256] per-expert byte offset for MIXED_IQ3_IQ2 (nullptr if uniform)
    uint8_t*  d_exp_dn_fmt = nullptr; // [256] 0=IQ3S, 1=IQ2S for MIXED_IQ3_IQ2 (nullptr if uniform)
    Sm75Format exp_gu_fmt = Sm75Format::IQ4XS;
    Sm75Format exp_dn_fmt = Sm75Format::Q4K;
    size_t exp_gu_stride = 0;
    size_t exp_dn_stride = 0;
    bool fwht_gu = false;
    bool fwht_dn = false;
};

struct PleLayerWeights {
    Sm75Matrix kv_proj;          // [10240, 2048] FP16 (key 8192 | val 2048)
    float* d_norm_key   = nullptr;
    float* d_norm_query = nullptr;
    float* d_norm_conv  = nullptr;
    half*  d_conv_w     = nullptr; // [8192, 4] FP16
};

struct StepTiming {
    double total_ms = 0.0;
    double ple_cpu_ms = 0.0;
    double gpu_ms = 0.0;
};

// v8 Pillar 5: Full Stochastic Sampling + Exact Lossless Speculative Rejection Sampling
struct SamplingParams {
    float    temp        = 0.0f;  // <= 0 => exact greedy fast path (0% overhead!)
    float    top_p       = 1.0f;  // (0, 1]
    int      top_k       = 0;     // <= 0 => off (all Top-128)
    float    min_p       = 0.0f;  // [0, 1)
    float    rep_penalty = 1.0f;  // >= 1.0f (1.0f => off)
    uint64_t seed        = 42;

    bool is_greedy_fast() const {
        return (temp <= 0.0f) && (rep_penalty <= 1.0f + 1e-6f);
    }
};

struct Top128Row {
    int32_t ids[128]    = {};
    float   vals[128]   = {};
    float   row_max     = 0.0f;
    float   Z_full      = 1.0f;
    float   query_logit = -1e30f;
};

// v8 Pillar 4 + V20.2 Pillar 1: Host-RAM Multi-Turn Prefix State Snapshot (GDN + PLE + Full/Tiered QSA KV + Envelopes!)
struct EngineStateSnapshot {
    int pos = 0;
    int32_t ple_ctx[2] = {-1, -1};
    int kv_qmode = 0;
    bool gdn_fp16 = false;
    bool is_tiered = false;
    std::vector<uint8_t> gdn_states;
    std::vector<uint8_t> gdn_convs;
    std::vector<uint8_t> ple_hist;
    std::vector<uint8_t> qsa_kv;
    std::vector<uint8_t> qsa_tail;
    std::vector<uint8_t> qsa_env;
    size_t mem_bytes() const {
        return gdn_states.size() + gdn_convs.size() + ple_hist.size() +
               qsa_kv.size() + qsa_tail.size() + qsa_env.size();
    }
};

class Qwen4Sm75Engine {
public:
    Qwen4Sm75Engine() = default;
    ~Qwen4Sm75Engine();
    Qwen4Sm75Engine(const Qwen4Sm75Engine&) = delete;
    Qwen4Sm75Engine& operator=(const Qwen4Sm75Engine&) = delete;

    bool init(const EngineConfig& cfg, std::string& err);
    void destroy();
    void reset();

    // Prefill a prompt of tokens (chunks of up to 256 tokens), returns greedy next token after last prompt token
    // (if out_top128 != nullptr, also extracts exact post-penalty Top-128 + Z for stochastic sampling!)
    bool prefill(const int32_t* tokens, int n_tokens, int32_t& next_token, double* prefill_ms = nullptr,
                 const std::function<void(const float* d_taps_packed, int n_ctx, int pos0)>& on_chunk_taps = nullptr,
                 Top128Row* out_top128 = nullptr, float samp_temp = 0.0f, float rep_penalty = 1.0f,
                 const int32_t* rep_ids = nullptr, int n_rep = 0);

    // Single-token bare decode (T=1, captured CUDA Graph!): feeds `tok` at current pos, returns greedy next token
    bool step_t1(int32_t tok, int32_t& next_token, StepTiming* tm = nullptr, float* d_tap_out = nullptr);

    // v8 Pillar 5 / V20.3: Stochastic sampling paths (lazy 16 MiB scratch -> 0 VRAM & 0% overhead in greedy mode!)
    bool step_t1_stochastic(int32_t tok, float temp, float rep_penalty,
                            const int32_t* rep_ids, int n_rep, Top128Row& out_row, StepTiming* tm = nullptr);
    bool verify_window_stochastic(const int32_t* draft_ids, int T, float temp, float rep_penalty,
                                  const int32_t* rep_ids, int n_rep, Top128Row* out_rows, StepTiming* tm = nullptr);
    bool verify_tree_stochastic(const int32_t* draft_ids, const int32_t* parent, const int32_t* depth,
                                const uint32_t* mask, int T, float temp, float rep_penalty,
                                const int32_t* rep_ids, int n_rep, Top128Row* out_rows, StepTiming* tm = nullptr);
    bool commit_stochastic(const int32_t* draft_ids, int T, int keep, const int32_t* win_path = nullptr);

    // Speculative verification window of T tokens (T in 2..max_spec_T):
    //   draft_ids[0] = anchor token (last emitted), draft_ids[1..T-1] = T-1 draft proposals
    //   Returns keep in [1..T] (number of accepted tokens including anchor) and next_tok (target prediction after last kept!)
    //   Automatically commits GDN/PLE/KV state for exactly `keep` tokens on GPU!
    bool verify_window(const int32_t* draft_ids, int T, int& keep, int32_t& next_tok, StepTiming* tm = nullptr);

    // Zero-VRAM Root-Branch Tree verification of T tokens (T in 2..max_spec_T, 100% bit-exact vs T=1!):
    //   Nodes 0..T-1 in topological order; every node t>=1 has parent[t]==t-1 or parent[t]==0.
    //   Outputs keep in [1..T], next_tok, and win_path_out[0..keep-1] (indices of accepted path, win_path_out[0]==0).
    bool verify_tree(const int32_t* draft_ids, const int32_t* parent, const int32_t* depth,
                     const uint32_t* mask, int T, int& keep, int32_t& next_tok,
                     int32_t* win_path_out, StepTiming* tm = nullptr);

    // Accessors for DFlash2 drafter integration (shares target LM head + packed tap hidden states!)
    const Sm75Matrix& lm_head_matrix() const { return lm_head_; }
    const TokenEmbedRam& embed_ram() const { return embed_ram_; }
    const float* d_taps_packed() const { return d_taps_packed_; } // [MAX_T, 5 * 2048] row-major taps at layers {19,23,27,31,35}
    int pos() const { return pos_; }
    int max_ctx() const { return cfg_.max_ctx; }
    bool is_tiered_kv() const { return tiered_kv_.is_ready(); }
    void warmup_tiered_seg_graphs();
    bool has_tiered_seg_graph(int T) const { return (T >= 2 && T <= MAX_T) && graph_ver_seg_ready_[T]; }
    bool has_ver_graph(int T) const { return (T >= 2 && T <= MAX_T) && (graph_ver_[T] != nullptr); }
    bool needs_tiered_resolve() const {
        static constexpr int kTieredSyncPos = (TieredKvManager::kSinkBlks + TieredKvManager::kLocalRing) * 64 - 32;
        return tiered_kv_.is_ready() && (pos_ >= kTieredSyncPos) && ((pos_ >> 4) != tiered_last_page_);
    }
    int kv_cap_toks() const { return tiered_kv_.is_ready() ? tiered_kv_.pool_toks() : cfg_.max_ctx; }
    int tiered_ring() const { return tiered_kv_.is_ready() ? TieredKvManager::kLocalRing : 0; }
    const TieredKvManager& tiered_kv() const { return tiered_kv_; }
    const EngineConfig& config() const { return cfg_; }
    bool recommend_shared_df2_head() const { return recommend_shared_df2_head_; }
    size_t effective_vram_free() const;
    cudaStream_t stream() const { return s_; }

    // Diagnostic: run 1 token eagerly with per-component GPU stage profiling (prints exact ms breakdown!)
    bool profile_forward(const int32_t* tokens, int T);
    bool profile_prefill(int T, int sim_pos);
    void diag_gdn_moe_stats(const int32_t* tokens, int T);
    bool run_kernel_selftest();

    // v7 Pillar 5: Self-Calibrated imatrix collection over calibration prompts!
    bool imat_cal_begin(std::string& err);
    bool imat_cal_save(const std::string& path, std::string& err);

    // v8 Pillar 3: Exact full-248,320-vocab autoregressive Perplexity evaluator (uses exact T=1 decode path!)
    bool eval_ppl(const int32_t* tokens, int n_tokens, double& out_ppl, double& out_mean_nll, double* out_ms = nullptr);

    // v8 Pillar 4: Host-RAM Multi-Turn Prefix KV + GDN State + PLE History Snapshot & Restore (0 diffs!)
    bool save_state_snapshot(EngineStateSnapshot& out);
    bool restore_state_snapshot(const EngineStateSnapshot& in);
    size_t estimate_snapshot_bytes(int pos_tokens) const;

private:
    static constexpr int L = 40;
    static constexpr int N_GDN = 30;
    static constexpr int N_QSA = 10;
    static constexpr int D = 2048;
    static constexpr int HC = 4;
    static constexpr int HD = 8192;
    static constexpr int LR = 256;
    static constexpr int N_EXP = 256;
    static constexpr int TOP_K = 8;
    static constexpr int I_MOE = 512;
    static constexpr int V = 248320;
    static constexpr float EPS = 1e-6f;
    static constexpr int GDN_HK = 16;
    static constexpr int GDN_HV = 32;
    static constexpr int GDN_S  = 128;
    static constexpr int QSA_NH = 16;
    static constexpr int QSA_NKV = 2;
    static constexpr int QSA_HD = 256;
    static constexpr int QSA_ROT = 64;
    static constexpr float ROPE_THETA = 10000000.0f;
    static constexpr int MAX_T = 16;
    static constexpr int PREFILL_T = 1536;     // Supports 816 (68-SM TU102), 1296 (108-SM GA100 A100/PG199), 1536 (128-SM AD102)!
    static constexpr int PREFILL_SUB_T = 1296; // Single-pass GDN & PLE up to 1296t (A100 1.000 wave, 2080 Ti caps at 816t!)

    EngineConfig cfg_;
    size_t vram_init_free_ = 0;
    bool   recommend_shared_df2_head_ = false;
    PleRamTable ple_ram_;
    TokenEmbedRam embed_ram_;

    // GPU weight slabs (allocated in a few clean contiguous blocks -> 0 fragmentation!)
    uint8_t* d_dense_slab_ = nullptr;
    uint8_t* d_f32_slab_   = nullptr;
    uint8_t* d_exp_gu_all_ = nullptr;
    uint8_t* d_exp_dn_all_ = nullptr;
    uint8_t* d_exp_meta_slab_ = nullptr; // per-expert offsets & formats for MIXED_IQ3_IQ2 / cold-expert UVA
    uint8_t* h_cold_exp_gu_     = nullptr; // v9 Track I: cudaHostAllocMapped cold experts GU (UVA zero-copy!)
    uint8_t* d_cold_exp_gu_uva_ = nullptr;
    uint8_t* h_cold_exp_dn_     = nullptr; // v9 Track I: cudaHostAllocMapped cold experts DN (UVA zero-copy!)
    uint8_t* d_cold_exp_dn_uva_ = nullptr;
    // v9.5 v3 CPU+GPU Cold-Expert Co-Execution (8 pinned P-cores AVX-VNNI + Pinned Spin-Mailbox!)
    CpuColdMoeEngine cpu_moe_;
    CpuMoeMailbox* h_cpu_mb_      = nullptr;
    CpuMoeMailbox* d_cpu_mb_      = nullptr;
    GpuCpuSync*    d_cpu_sync_    = nullptr;
    uint8_t*       d_exp_is_cold_ = nullptr; // [L, N_EXP] 1 = executed on CPU, 0 = GPU VRAM
    size_t exp_gu_stride_ = 0;
    size_t exp_dn_stride_ = 0;

    // v7 Pillar 5: imatrix calibration GPU accumulators (allocated only when imat_cal_begin() is called!)
    bool     imat_cal_active_ = false;
    uint64_t imat_cal_tokens_ = 0;
    float*    d_cal_h_gu_     = nullptr; // [L, D]
    float*    d_cal_h_dn_     = nullptr; // [L, I_MOE]
    uint64_t* d_cal_exp_freq_ = nullptr; // [L, N_EXP]
    double*   d_cal_exp_wsum_ = nullptr; // [L, N_EXP]

    LayerWeights layers_[L];
    PleLayerWeights ple_w_;
    HcLayerWeights out_hc_;
    Sm75Matrix lm_head_;

    // Runtime recurrent / KV state
    void*  d_gdn_states_[N_GDN] = {};
    float* d_gdn_convs_[N_GDN]  = {};
    void*  d_qsa_k_[N_QSA]      = {};
    void*  d_qsa_v_[N_QSA]      = {};
    half*  d_qsa_kmin_[N_QSA]   = {}; // v9 Pillar 4: [max_ctx/64, 2, 256] Quest block min envelope (only if qsa_sparse_k > 0)
    half*  d_qsa_kmax_[N_QSA]   = {}; // v9 Pillar 4: [max_ctx/64, 2, 256] Quest block max envelope
    half** d_ptr_qsa_kmin_      = nullptr;
    half** d_ptr_qsa_kmax_      = nullptr;
    int32_t* d_qsa_blk_list_      = nullptr; // [N_QSA, 2, 512] cached per-layer Quest logical block list
    int32_t* d_qsa_n_blks_        = nullptr; // [N_QSA, 2]
    int32_t* d_qsa_sparse_page_   = nullptr; // [N_QSA, 2] (-1 = uninitialized)
    float*   d_qsa_sparse_scores_ = nullptr; // [2, 16384] 128 KiB L2-hot scratch for 68-SM 1M Quest scorer
    // v10 Pillar 3A: Tiered 512K-1M Host-RAM Q8_0 KV Pool + GPU Slot List!
    TieredKvManager tiered_kv_;
    int32_t* d_qsa_slot_list_     = nullptr; // [N_QSA, 2, 512] resolved GPU pool slots for Tiered KV decode
    int32_t* d_qsa_slot_n_blks_   = nullptr; // [N_QSA, 2]
    int32_t* h_pf_sp_blks_        = nullptr; // pinned [2, 512] staging for Track II --pf-sparse prefill
    int32_t* h_pf_sp_n_           = nullptr; // pinned [2]
    int      tiered_last_page_    = -1;
    int      tiered_flushed_blk_  = 0;
    bool     tiered_lru_warmed_   = false;
    float* d_ple_hist_          = nullptr; // [8192, 9]

    // Saved per-GDN-layer buffers for speculative commit (T <= 16)
    float* d_gdn_qkvz_sav_[N_GDN] = {};
    float* d_gdn_qkv_sav_[N_GDN]  = {};
    float* d_gdn_gate_sav_[N_GDN] = {};
    float* d_gdn_beta_sav_[N_GDN] = {};
    float** d_ptr_conv_hists_ = nullptr;
    float** d_ptr_qkvz_sav_   = nullptr;
    void**  d_ptr_states_     = nullptr;
    float** d_ptr_qkv_sav_    = nullptr;
    float** d_ptr_gate_sav_   = nullptr;
    float** d_ptr_beta_sav_   = nullptr;
    void**  d_ptr_qsa_k_      = nullptr;
    void**  d_ptr_qsa_v_      = nullptr;

    // Shared scratch buffers
    uint8_t* d_scratch_slab_ = nullptr;
    float* d_x0_       = nullptr; // [MAX_T, D]
    float* d_ple_emb_  = nullptr; // [MAX_T, D]
    float* d_R_        = nullptr; // [MAX_T, HD]
    float* d_xn_       = nullptr; // [MAX_T, HD]
    float* d_down_inj_ = nullptr; // [MAX_T, 260]
    float* d_inj_      = nullptr; // [MAX_T, 4]
    float* d_hc_gate_  = nullptr; // [MAX_T, HD]
    float* d_mixed_    = nullptr; // [MAX_T, D]
    float* d_ple_kv_   = nullptr; // [MAX_T, 10240]
    float* d_ple_gated_= nullptr; // [MAX_T, HD]
    float* d_ple_normg_= nullptr; // [MAX_T, HD]
    float* d_gdn_ab_   = nullptr; // [MAX_T, 64]
    float* d_gdn_y_    = nullptr; // [MAX_T, 4096]
    float* d_gdn_ss_   = nullptr; // [32, MAX_T, 4] partial RMS sum-of-squares for 128-block GDN!
    float* d_gdn_pivot_= nullptr; // [32, 128, 128] 2.0 MiB shared L2-resident scratch for 1-pivot mid-chain tree!
    float* d_hc_ss_part_ = nullptr; // [MAX_T, 4, 128] partial RMS sum-of-squares for 64-block HC Norm+Quant!
    float* d_qsa_qkv_  = nullptr; // [MAX_T, 9216]
    float* d_qsa_qrot_ = nullptr; // [MAX_T, 4096]
    float* d_qsa_scr_  = nullptr; // [MAX_T, 16, 16, 258]
    float* d_qsa_out_  = nullptr; // [MAX_T, 4096]
    float* d_block_out_= nullptr; // [MAX_T, D]
    float* d_rlogits_  = nullptr; // [MAX_T, 257]
    int32_t* d_topk_ids_ = nullptr; // [MAX_T, 8]
    float* d_topk_w_   = nullptr; // [MAX_T, 8]
    float* d_sh_gate_  = nullptr; // [MAX_T]
    float* d_sh_gu_    = nullptr; // [MAX_T, 1024]
    float* d_sh_y_     = nullptr; // [MAX_T, D]
    float* d_logits_   = nullptr; // [MAX_T, V]
    float* d_split_    = nullptr; // [16, MAX_T, 8192]
    float* d_split_sh_ = nullptr; // [16, MAX_T, 2048] for shared expert Split-K on s_sh_!
    int32_t* d_pos0_   = nullptr; // [1]
    int32_t* d_draft_ids_ = nullptr; // [MAX_T]
    int32_t* d_argmax_ = nullptr; // [MAX_T]
    int32_t* d_keep_   = nullptr; // [1]
    int32_t* d_next_tok_ = nullptr; // [1]
    int32_t* d_tree_parent_ = nullptr; // [MAX_T]
    int32_t* d_tree_depth_  = nullptr; // [MAX_T]
    uint32_t* d_tree_mask_  = nullptr; // [MAX_T]
    int32_t* d_win_path_    = nullptr; // [MAX_T]
    float* d_taps_packed_ = nullptr; // [MAX_T, 5 * D] packed block-input taps at layers {20,24,28,32,36} for DFlash2!
    int32_t* d_bar_state_ = nullptr; // [16] lock-free grid barrier / last-block counters
    float*   d_arg_val_   = nullptr; // [MAX_T, 8192] fused LM Head per-block argmax values
    int32_t* d_arg_idx_   = nullptr; // [MAX_T, 8192] fused LM Head per-block argmax indices
    bool has_68_sms_ = false;
    bool can_mega_hc_ = false;
    bool can_mega_hc_v2_ = false;

    QuantAct act_hd_, act_lr_, act_d_, act_4096_, act_512_;
    MoeGroupPlan moe_plan_;

    // Pinned host staging buffers for zero-stall H2D/D2H (< 2 us!)
    float*   h_x0_pin_      = nullptr; // [MAX_T, D]
    float*   h_ple_pin_     = nullptr; // [MAX_T, D]
    int32_t* h_meta_pin_    = nullptr; // [32] (pos0, draft_ids[16], keep, next_tok, argmax[16])

    // v8 Pillar 1: Lazy large-chunk prefill slab (256t or auto-128t fallback) + double-buffered async PLE + Prefill Graph!
    int      pf_cap_T_         = 0;
    int      pf_sub_T_         = PREFILL_SUB_T;
    uint8_t* d_pf_slab_        = nullptr;
    float*   h_pf_x0_pin_[2]   = {}; // [2][pf_cap_T_, D]
    float*   h_pf_ple_pin_[2]  = {}; // [2][pf_cap_T_, D]
    int32_t* h_pf_pos0_pin_    = nullptr; // [2]
    cudaEvent_t ev_pf_h2d_[2]  = {};
    cudaGraphExec_t graph_pf_[2] = {}; // [0]=no_taps, [1]=with_taps for chunk==pf_cap_T_
    cudaGraphExec_t graph_pf_seg_[2][N_QSA + 1] = {}; // v13 Phase 2D: 11-segment Tiered 262K Prefill Graphs!
    bool graph_pf_seg_ready_[2] = {};
    bool graph_pf_seg_tried_[2] = {};
    float* pf_x0_       = nullptr;
    float* pf_ple_emb_  = nullptr;
    float* pf_R_        = nullptr;
    half*  pf_xn_h_     = nullptr; // v10 Pillar 1B: FP16 pf_xn halves HC DRAM traffic!
    float* pf_down_inj_ = nullptr;
    float* pf_inj_      = nullptr;
    float* pf_mixed_    = nullptr;
    float* pf_ple_kv_   = nullptr;
    float* pf_ple_gated_= nullptr;
    float* pf_ple_normg_= nullptr;
    float* pf_gdn_ab_   = nullptr; // [cap_T, 64] non-aliased GDN alpha/beta precomp inside GDN union!
    float* pf_gdn_qkvz_ = nullptr;
    float* pf_gdn_qkv_  = nullptr;
    float* pf_gdn_gate_ = nullptr;
    float* pf_gdn_beta_ = nullptr;
    float* pf_gdn_y_    = nullptr;
    float* pf_gdn_ss_   = nullptr;
    GdnWyScratch pf_wy_;
    float* pf_qsa_qkv_  = nullptr;
    float* pf_qsa_qrot_ = nullptr;
    float* pf_qsa_scr_  = nullptr;
    float* pf_qsa_out_  = nullptr;
    float* pf_qsa_block_out_ = nullptr;
    float* pf_block_out_= nullptr;
    float* pf_rlogits_  = nullptr;
    int32_t* pf_topk_ids_ = nullptr;
    float* pf_topk_w_   = nullptr;
    float* pf_sh_gate_  = nullptr;
    float* pf_sh_gu_    = nullptr;
    float* pf_sh_y_     = nullptr;
    float* pf_taps_packed_ = nullptr;
    int    pf_taps_cap_    = 0;
    QuantAct pf_act_hd_, pf_act_lr_, pf_act_d_, pf_act_4096_, pf_qsa_act_4096_, pf_act_512_;
    MoeGroupPlan pf_moe_plan_;
    bool ensure_prefill_slab();
    bool ensure_graph_pf(bool need_taps, std::string& err);
    bool ensure_graph_pf_seg(bool need_taps, std::string& err);
    void launch_prefill_tiered_graphed(int T, bool need_taps, cudaStream_t st, int pos0_val, bool is_last_chunk);
    void run_qsa_prefill_tiered(int qi, int sub_pos0, int tc,
                                const float* q_rot, const float* qkv_all,
                                const int32_t* pos_ptr,
                                float* qsa_scr, float* qsa_out, QuantAct& out_act4096,
                                cudaStream_t st, bool warm_lru = false, int prestaged_batches = 0);
    void record_prefill_chunk(int T, bool need_taps, cudaStream_t st, int pos0_val = 0, bool is_last_chunk = false, int seg_idx = -1);

    cudaStream_t s_ = nullptr;
    cudaStream_t s_sh_ = nullptr; // secondary stream for overlapping async Commit Graph with next round's DFlash2!
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;
    bool commit_pending_ = false;
    void flush_pending_commit();

    // Captured CUDA Graphs: T=1 (bare decode), 11-segment T=1 Tiered page-boundary, and T=2..MAX_T verify + shared commit
    cudaGraphExec_t graph_t1_ = nullptr;
    cudaGraphExec_t graph_t1_seg_[N_QSA + 1] = {};
    bool graph_t1_seg_ready_ = false;
    bool graph_t1_seg_tried_ = false;
    cudaGraphExec_t graph_ver_[MAX_T + 1] = {};
    cudaGraphExec_t graph_ver_seg_[MAX_T + 1][N_QSA + 1] = {};
    bool graph_ver_seg_ready_[MAX_T + 1] = {};
    bool graph_ver_seg_tried_[MAX_T + 1] = {};
    cudaGraphExec_t graph_com_ = nullptr;

    // v8 Pillar 5: Lazy stochastic sampling slab & captured full-logits CUDA Graphs (0 bytes in greedy mode!)
    static constexpr int MAX_REP_IDS = 512;
    uint8_t* d_samp_slab_      = nullptr;
    float*   d_samp_logits_    = nullptr; // [MAX_T, V]
    int32_t* d_samp_rep_ids_   = nullptr; // [MAX_REP_IDS]
    int32_t* d_samp_query_ids_ = nullptr; // [MAX_T]
    int32_t* d_samp_top_ids_   = nullptr; // [MAX_T, 128]
    float*   d_samp_top_vals_  = nullptr; // [MAX_T, 128]
    float*   d_samp_stats_     = nullptr; // [MAX_T, 3]
    int32_t* h_samp_rep_pin_   = nullptr; // [MAX_REP_IDS]
    int32_t* h_samp_q_pin_     = nullptr; // [MAX_T]
    int32_t* h_samp_tids_pin_  = nullptr; // [MAX_T, 128]
    float*   h_samp_tvals_pin_ = nullptr; // [MAX_T, 128]
    float*   h_samp_stats_pin_ = nullptr; // [MAX_T, 3]
    cudaGraphExec_t graph_t1_samp_ = nullptr;
    cudaGraphExec_t graph_t1_samp_seg_last_ = nullptr;
    cudaGraphExec_t graph_ver_samp_[MAX_T + 1] = {};
    cudaGraphExec_t graph_ver_samp_seg_last_[MAX_T + 1] = {};
    bool ensure_samp_bufs();
    bool ensure_graph_t1_samp(std::string& err);
    bool ensure_graph_t1_samp_seg_last(std::string& err);
    bool ensure_graph_ver_samp(int T, std::string& err);
    bool ensure_graph_ver_samp_seg_last(int T, std::string& err);

    // Conversation position & PLE predecessor context
    int pos_ = 0;
    int32_t ple_ctx_[2] = {-1, -1};

    struct StageEvTimer {
        static constexpr int kNStages = 14;
        std::vector<cudaEvent_t> evs;
        std::vector<int>         stage_id;
        int                      cur = 0;
        void init(int cap) {
            evs.resize(cap * 2);
            stage_id.reserve(cap);
            for (auto& e : evs) cudaEventCreate(&e);
            cur = 0;
        }
        void destroy() {
            for (auto& e : evs) cudaEventDestroy(e);
            evs.clear(); stage_id.clear(); cur = 0;
        }
        void reset() { cur = 0; stage_id.clear(); }
        int begin(int sid, cudaStream_t st) {
            int id = cur++;
            stage_id.push_back(sid);
            cudaEventRecord(evs[id * 2], st);
            return id;
        }
        void end(int id, cudaStream_t st) { cudaEventRecord(evs[id * 2 + 1], st); }
        void sum_ms(double out[kNStages]) const {
            for (int i = 0; i < kNStages; ++i) out[i] = 0.0;
            for (int i = 0; i < cur; ++i) {
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, evs[i * 2], evs[i * 2 + 1]);
                out[stage_id[i]] += ms;
            }
        }
    };

    void record_forward(int T, bool commit_state, bool compute_logits, bool spec_accept, cudaStream_t st,
                        uint32_t skip_mask = 0, bool allow_sparse = true, bool tiered_resolve = false,
                        bool warm_lru = false, int seg_idx = -1, StageEvTimer* stimer = nullptr,
                        int stop_layer = -1, int stop_stage = 0);
    void record_commit(cudaStream_t st);
    bool ensure_graph_t1(std::string& err);
    bool ensure_graph_t1_seg(std::string& err);
    bool ensure_graph_ver_seg(int T, std::string& err);
    bool ensure_graph_spec(int T, std::string& err);
};

} // namespace q4sm75
