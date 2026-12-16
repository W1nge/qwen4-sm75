#include "engine.hpp"
#include "vram_planner.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <thread>
#ifdef _WIN32
#include <direct.h>
#endif

namespace q4sm75 {

// Zero-cost empty kernel compiled into the exact same Fatbin as sm75_gemm/qwen4_ops,
// used only with cudaFuncGetAttributes() to report active SASS/PTX arch truthfully.
static __global__ void k_v20_arch_probe() {}

size_t Qwen4Sm75Engine::effective_vram_free() const {
    size_t vf = 0, vt = 0;
    cudaMemGetInfo(&vf, &vt);
    if (cfg_.vram_cap_gb > 0.0f && vram_init_free_ > 0) {
        const size_t cap_b  = (size_t)((double)cfg_.vram_cap_gb * 1073741824.0);
        const size_t used_b = (vram_init_free_ > vf) ? (vram_init_free_ - vf) : 0ULL;
        const size_t virt_f = (cap_b > used_b) ? (cap_b - used_b) : 0ULL;
        return std::min(vf, virt_f);
    }
    return vf;
}

static uint64_t get_file_size64(const std::string& path) {
#ifdef _WIN32
    struct __stat64 st{};
    if (_stat64(path.c_str(), &st) != 0) return 0;
    return (uint64_t)st.st_size;
#else
    struct stat st{};
    if (stat(path.c_str(), &st) != 0) return 0;
    return (uint64_t)st.st_size;
#endif
}

static void mkdir_p_simple(const std::string& dir) {
    if (dir.empty()) return;
    std::string cur;
    for (size_t i = 0; i < dir.size(); ++i) {
        char c = dir[i];
        cur.push_back(c);
        if ((c == '/' || c == '\\') && cur.size() > 1 && !(cur.size() == 3 && cur[1] == ':')) {
#ifdef _WIN32
            _mkdir(cur.c_str());
#else
            mkdir(cur.c_str(), 0755);
#endif
        }
    }
#ifdef _WIN32
    _mkdir(cur.c_str());
#else
    mkdir(cur.c_str(), 0755);
#endif
}

static bool write_all_padded(FILE* f, const void* data, size_t nbytes, size_t padded_bytes) {
    if (nbytes > 0 && std::fwrite(data, 1, nbytes, f) != nbytes) return false;
    if (padded_bytes > nbytes) {
        static const uint8_t zeros[256] = {};
        size_t rem = padded_bytes - nbytes;
        while (rem > 0) {
            size_t ch = std::min(rem, sizeof(zeros));
            if (std::fwrite(zeros, 1, ch, f) != ch) return false;
            rem -= ch;
        }
    }
    return true;
}

static uint64_t fnv1a_bytes(const void* data, size_t n) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

struct Sm75CacheHeader {
    char     magic[8];        // "Q4SM75C1" or "Q4SM75C2"
    uint32_t version;         // 1 (legacy) or 2 (v7 imatrix + hot/cold!)
    uint32_t n_mats;
    uint32_t n_f32s;
    uint32_t moe_qmode;
    uint64_t trunk_size;
    uint64_t dense_bytes;
    uint64_t f32_bytes;
    uint64_t tot_gu_bytes;
    uint64_t tot_dn_bytes;
    uint64_t total_file_bytes;
};

struct Sm75CacheV2Ext {
    uint64_t imat_hash;
    uint32_t hot_pct;
    uint32_t reserved;
};

struct Sm75CacheMatEntry {
    uint32_t fmt;
    int32_t  M, M_pad, K;
    uint64_t off;
    uint64_t qh_off, qh_bytes, meta_off, meta_bytes, total_bytes;
};

#define CK_RET(x, msg) do { cudaError_t _e = (x); if (_e != cudaSuccess) { err = std::string(msg) + ": " + cudaGetErrorString(_e); return false; } } while(0)

static inline size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

struct AllocCursor {
    size_t pos = 0;
    uint8_t* base = nullptr;
    template <class T> T* take(size_t count) {
        size_t off = align256(pos);
        pos = off + count * sizeof(T);
        return base ? reinterpret_cast<T*>(base + off) : nullptr;
    }
};

Qwen4Sm75Engine::~Qwen4Sm75Engine() { destroy(); }

void Qwen4Sm75Engine::flush_pending_commit() {
    if (commit_pending_) {
        if (s_sh_) cudaStreamSynchronize(s_sh_);
        commit_pending_ = false;
    }
}

void Qwen4Sm75Engine::destroy() {
    flush_pending_commit();
    if (graph_t1_) { cudaGraphExecDestroy(graph_t1_); graph_t1_ = nullptr; }
    for (int i = 0; i <= N_QSA; ++i) {
        if (graph_t1_seg_[i]) { cudaGraphExecDestroy(graph_t1_seg_[i]); graph_t1_seg_[i] = nullptr; }
    }
    graph_t1_seg_ready_ = false;
    graph_t1_seg_tried_ = false;
    if (graph_t1_samp_) { cudaGraphExecDestroy(graph_t1_samp_); graph_t1_samp_ = nullptr; }
    if (graph_t1_samp_seg_last_) { cudaGraphExecDestroy(graph_t1_samp_seg_last_); graph_t1_samp_seg_last_ = nullptr; }
    for (int i = 0; i < 2; ++i) {
        if (graph_pf_[i]) { cudaGraphExecDestroy(graph_pf_[i]); graph_pf_[i] = nullptr; }
        for (int s = 0; s <= N_QSA; ++s) {
            if (graph_pf_seg_[i][s]) { cudaGraphExecDestroy(graph_pf_seg_[i][s]); graph_pf_seg_[i][s] = nullptr; }
        }
        graph_pf_seg_ready_[i] = false;
        graph_pf_seg_tried_[i] = false;
        if (ev_pf_h2d_[i]) { cudaEventDestroy(ev_pf_h2d_[i]); ev_pf_h2d_[i] = nullptr; }
    }
    for (int i = 0; i <= MAX_T; ++i) {
        if (graph_ver_[i]) { cudaGraphExecDestroy(graph_ver_[i]); graph_ver_[i] = nullptr; }
        for (int s = 0; s <= N_QSA; ++s) {
            if (graph_ver_seg_[i][s]) { cudaGraphExecDestroy(graph_ver_seg_[i][s]); graph_ver_seg_[i][s] = nullptr; }
        }
        graph_ver_seg_ready_[i] = false;
        graph_ver_seg_tried_[i] = false;
        if (graph_ver_samp_[i]) { cudaGraphExecDestroy(graph_ver_samp_[i]); graph_ver_samp_[i] = nullptr; }
        if (graph_ver_samp_seg_last_[i]) { cudaGraphExecDestroy(graph_ver_samp_seg_last_[i]); graph_ver_samp_seg_last_[i] = nullptr; }
    }
    if (graph_com_) { cudaGraphExecDestroy(graph_com_); graph_com_ = nullptr; }
    if (ev_fork_) { cudaEventDestroy(ev_fork_); ev_fork_ = nullptr; }
    if (ev_join_) { cudaEventDestroy(ev_join_); ev_join_ = nullptr; }
    if (s_sh_) { cudaStreamDestroy(s_sh_); s_sh_ = nullptr; }
    if (s_) { cudaStreamDestroy(s_); s_ = nullptr; }

    auto cfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cfree(d_dense_slab_);
    cfree(d_f32_slab_);
    cpu_moe_.destroy();
    if (h_cpu_mb_) { cudaFreeHost(h_cpu_mb_); h_cpu_mb_ = nullptr; d_cpu_mb_ = nullptr; }
    cfree(d_cpu_sync_);
    cfree(d_exp_is_cold_);
    cfree(d_exp_gu_all_);
    cfree(d_exp_dn_all_);
    cfree(d_exp_meta_slab_);
    if (h_cold_exp_gu_) { cudaFreeHost(h_cold_exp_gu_); h_cold_exp_gu_ = nullptr; d_cold_exp_gu_uva_ = nullptr; }
    if (h_cold_exp_dn_) { cudaFreeHost(h_cold_exp_dn_); h_cold_exp_dn_ = nullptr; d_cold_exp_dn_uva_ = nullptr; }
    cfree(d_cal_h_gu_);
    cfree(d_cal_h_dn_);
    cfree(d_cal_exp_freq_);
    cfree(d_cal_exp_wsum_);
    imat_cal_active_ = false;
    imat_cal_tokens_ = 0;
    cfree(d_scratch_slab_);
    cfree(d_pf_slab_);
    cfree(d_samp_slab_);
    d_samp_logits_ = nullptr; d_samp_rep_ids_ = nullptr; d_samp_query_ids_ = nullptr;
    d_samp_top_ids_ = nullptr; d_samp_top_vals_ = nullptr; d_samp_stats_ = nullptr;
    for (int i = 0; i < N_GDN; ++i) {
        cfree(d_gdn_states_[i]); cfree(d_gdn_convs_[i]);
        cfree(d_gdn_qkvz_sav_[i]); cfree(d_gdn_qkv_sav_[i]);
        cfree(d_gdn_gate_sav_[i]); cfree(d_gdn_beta_sav_[i]);
    }
    for (int i = 0; i < N_QSA; ++i) { cfree(d_qsa_k_[i]); cfree(d_qsa_v_[i]); cfree(d_qsa_kmin_[i]); cfree(d_qsa_kmax_[i]); }
    cfree(d_ple_hist_);
    cfree(d_ptr_conv_hists_); cfree(d_ptr_qkvz_sav_); cfree(d_ptr_states_);
    cfree(d_ptr_qkv_sav_); cfree(d_ptr_gate_sav_); cfree(d_ptr_beta_sav_);
    cfree(d_ptr_qsa_k_); cfree(d_ptr_qsa_v_);
    cfree(d_ptr_qsa_kmin_); cfree(d_ptr_qsa_kmax_);
    cfree(d_qsa_blk_list_); cfree(d_qsa_n_blks_); cfree(d_qsa_sparse_page_); cfree(d_qsa_sparse_scores_);
    tiered_kv_.destroy();
    cfree(d_qsa_slot_list_); cfree(d_qsa_slot_n_blks_);
    if (h_pf_sp_blks_) { cudaFreeHost(h_pf_sp_blks_); h_pf_sp_blks_ = nullptr; }
    if (h_pf_sp_n_)    { cudaFreeHost(h_pf_sp_n_);    h_pf_sp_n_    = nullptr; }
    tiered_last_page_   = -1;
    tiered_flushed_blk_ = 0;

    if (h_x0_pin_) { cudaFreeHost(h_x0_pin_); h_x0_pin_ = nullptr; }
    if (h_ple_pin_) { cudaFreeHost(h_ple_pin_); h_ple_pin_ = nullptr; }
    if (h_meta_pin_) { cudaFreeHost(h_meta_pin_); h_meta_pin_ = nullptr; }
    for (int i = 0; i < 2; ++i) {
        if (h_pf_x0_pin_[i])  { cudaFreeHost(h_pf_x0_pin_[i]);  h_pf_x0_pin_[i]  = nullptr; }
        if (h_pf_ple_pin_[i]) { cudaFreeHost(h_pf_ple_pin_[i]); h_pf_ple_pin_[i] = nullptr; }
    }
    if (h_pf_pos0_pin_) { cudaFreeHost(h_pf_pos0_pin_); h_pf_pos0_pin_ = nullptr; }
    if (h_samp_rep_pin_)   { cudaFreeHost(h_samp_rep_pin_);   h_samp_rep_pin_   = nullptr; }
    if (h_samp_q_pin_)     { cudaFreeHost(h_samp_q_pin_);     h_samp_q_pin_     = nullptr; }
    if (h_samp_tids_pin_)  { cudaFreeHost(h_samp_tids_pin_);  h_samp_tids_pin_  = nullptr; }
    if (h_samp_tvals_pin_) { cudaFreeHost(h_samp_tvals_pin_); h_samp_tvals_pin_ = nullptr; }
    if (h_samp_stats_pin_) { cudaFreeHost(h_samp_stats_pin_); h_samp_stats_pin_ = nullptr; }
    pf_cap_T_ = 0;
    ple_ram_.close();
}

bool Qwen4Sm75Engine::init(const EngineConfig& cfg, std::string& err) {
    destroy();
    cfg_ = cfg;
    if (cfg_.w4a8_dense) {
        if (cfg_.dense_qmode == 0) cfg_.dense_qmode = 1;
        cfg_.w4_hc = true;
        cfg_.w4_lm = true;
    }
    cfg_.moe_topk = std::clamp(cfg_.moe_topk, 4, TOP_K);
    if (cfg_.moe_topk_mid > 0) cfg_.moe_topk_mid = std::clamp(cfg_.moe_topk_mid, 4, TOP_K);
    if (cfg_.tiered_kv == 1) cfg_.kv_qmode = 1;
    cfg_.max_ctx = std::min(cfg_.max_ctx, TieredKvManager::kMaxBlocks * TieredKvManager::kBlockToks);
    auto t_start = std::chrono::steady_clock::now();

    // Eliminate Windows WDDM WaitForSingleObject thread-sleep wakeup jitter (~0.25-0.45 ms/round!)
    // + enable cudaDeviceMapHost for v9 Track I zero-copy UVA cold-expert pinning!
    cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost);
    cudaGetLastError(); // clear benign cudaErrorSetOnActiveProcess if already initialized
    CK_RET(cudaSetDevice(0), "cudaSetDevice");
    cudaDeviceProp dprop{};
    cudaGetDeviceProperties(&dprop, 0);
    const int sm_count = dprop.multiProcessorCount;
    sm75_set_gpu_sm_count(sm_count);
    op_set_gpu_sm_count(sm_count);
    has_68_sms_ = (sm_count >= 68);
    can_mega_hc_ = has_68_sms_ && hc_mega_supported();
    can_mega_hc_v2_ = has_68_sms_ && hc_mega_v2_supported();
    if (cfg_.prefill_chunk <= 0) {
        if (sm_count == 68) {
            cfg_.prefill_chunk = 816;   // TU102 (RTX 2080 Ti): 34x24 = 17x48 -> exact 1.000 wave on 68 SMs!
        } else if (sm_count == 108) {
            cfg_.prefill_chunk = 1296;  // GA100 (A100 / PG199): 54x24 = 27x48 -> exact 1.000 wave on 108 SMs!
        } else if (sm_count >= 128) {
            cfg_.prefill_chunk = 1536;  // AD102/GB202 (RTX 4090 / H100 / 5090): 64x24 = 32x48 -> exact 1.000 wave!
        } else {
            // V20 Pillar II: Universal 48-tok aligned wave chunk across 28..127 SMs (e.g., 28->384, 46->528, 82->960!)
            cfg_.prefill_chunk = std::clamp(((sm_count * 12) / 48) * 48, 384, PREFILL_T);
        }
    }
    std::fprintf(stderr, "[qwen4-sm75] GPU: %s (sm_%d%d, %d SMs, L2=%.1f MiB, auto prefill_chunk=%d)\n",
                 dprop.name, dprop.major, dprop.minor, sm_count, dprop.l2CacheSize / 1048576.0, cfg_.prefill_chunk);
    size_t vfree0 = 0, vtot0 = 0;
    cudaMemGetInfo(&vfree0, &vtot0);
    vram_init_free_ = vfree0;

    // V20 Pillar III: Auto-VRAM & Hardware Tier Planner (runs before any weight allocation!)
    cudaFuncAttributes probe_attr{};
    int active_bin_ver = dprop.major * 10 + dprop.minor;
    int active_ptx_ver = active_bin_ver;
    if (cudaFuncGetAttributes(&probe_attr, (const void*)k_v20_arch_probe) == cudaSuccess) {
        if (probe_attr.binaryVersion > 0) active_bin_ver = probe_attr.binaryVersion;
        if (probe_attr.ptxVersion > 0)    active_ptx_ver = probe_attr.ptxVersion;
    }
    VramPlanReport vplan{};
    if (!apply_vram_planner(cfg_, dprop, vfree0, vtot0, active_bin_ver, active_ptx_ver, vplan, err)) {
        return false;
    }
    recommend_shared_df2_head_ = vplan.recommend_shared_df2_head;
    cfg_.max_ctx = std::min(cfg_.max_ctx, TieredKvManager::kMaxBlocks * TieredKvManager::kBlockToks);

    const bool is_lossless = (cfg_.dense_qmode == 0 && !cfg_.w4_hc && !cfg_.w4_lm &&
                              !cfg_.gdn_fp16 && !cfg_.core_lm_head && cfg_.kv_qmode == 0 &&
                              cfg_.moe_qmode == 0 && cfg_.moe_topk == TOP_K &&
                              cfg_.moe_topk_mid == 0 && cfg_.moe_drop_w <= 0.0f &&
                              cfg_.cold_exp_ram_pct == 0);
    if (is_lossless) {
        std::fprintf(stderr, "[qwen4-sm75] GPU VRAM before load: %.2f GiB free / %.2f GiB total (mode=Lossless-UD-IQ4_XS)\n",
                     vfree0 / 1073741824.0, vtot0 / 1073741824.0);
    } else {
        const char* dq_s = (cfg_.dense_qmode == 2) ? "IQ4XS" : (cfg_.dense_qmode == 1 ? "Q4K" : "Lossless");
        const char* mq_s = (cfg_.moe_qmode == 6) ? "MixGU+IQ3DN"
                         : (cfg_.moe_qmode == 5) ? "IQ2GU+IQ3DN"
                         : (cfg_.moe_qmode == 4) ? "MixIQ3/IQ2"
                         : (cfg_.moe_qmode == 3) ? "Q2K"
                         : (cfg_.moe_qmode == 2) ? "Q2GU+IQ3DN"
                         : (cfg_.moe_qmode == 1) ? "IQ3S" : "IQ4+Q4";
        const char* kv_s = (cfg_.kv_qmode == 2) ? "Q4_0" : (cfg_.kv_qmode == 1 ? "Q8_0" : "FP16");
        std::fprintf(stderr,
                     "[qwen4-sm75] GPU VRAM before load: %.2f GiB free / %.2f GiB total (mode=%s dense=%s moe=%s%s%s kv=%s sparse=%d cold_ram=%d%% w4_hc=%d w4_lm=%d core152k=%d gdn_fp16=%d topk=%d/%d drop_w=%.3f edge=%d)\n",
                     vfree0 / 1073741824.0, vtot0 / 1073741824.0,
                     (cfg_.moe_qmode > 0 || cfg_.moe_topk_mid > 0) ? "Crazy" : ((cfg_.dense_qmode == 0 && !cfg_.w4_hc && !cfg_.w4_lm && !cfg_.gdn_fp16 && !cfg_.core_lm_head && cfg_.moe_topk == TOP_K) ? "Lossless-UD-IQ4_XS" : "Surgical"),
                     dq_s, mq_s, cfg_.moe_imatrix.empty() ? "" : "+imat", cfg_.moe_fwht ? "+fwht" : "",
                     kv_s, cfg_.qsa_sparse_k, cfg_.cold_exp_ram_pct, (int)cfg_.w4_hc, (int)cfg_.w4_lm, (int)cfg_.core_lm_head,
                     (int)cfg_.gdn_fp16, cfg_.moe_topk, cfg_.moe_topk_mid > 0 ? cfg_.moe_topk_mid : cfg_.moe_topk,
                     cfg_.moe_drop_w, cfg_.moe_edge_n);
    }

    // 1. Open trunk GGUF
    GgufFile gf;
    if (!gf.open(cfg_.trunk_gguf, err)) return false;

    // 2. Load Token Embeddings into RAM (333 MiB)
    if (!embed_ram_.init(gf, err)) return false;
    std::fprintf(stderr, "[qwen4-sm75] token_embd in RAM: %.1f MiB\n", embed_ram_.bytes() / 1048576.0);

    // 3. v12 Phase 3D: Launch PLE 10.73 GiB NVMe->RAM load CONCURRENTLY with .sm75cache GPU streaming!
    //    PleRamTable::init only reads immutable in-memory KV maps from `gf` (zero file I/O on `gf`).
    //    RAII guard guarantees safe thread join BEFORE `gf` goes out of scope on any early error return!
    std::thread ple_thr;
    bool ple_ok = true;
    std::string ple_err;
    struct PleJoiner {
        std::thread& t;
        ~PleJoiner() { if (t.joinable()) t.join(); }
    } ple_joiner{ple_thr};
    if (!cfg_.ple_gguf.empty()) {
        ple_thr = std::thread([&]() {
            ple_ok = ple_ram_.init(gf, cfg_.ple_gguf, cfg_.ple_in_ram, ple_err);
        });
    }

    // 4. Build deterministic manifest for Dense, F32 vectors, and Heterogeneous MoE layers
    //    (shared between .sm75cache fast-load HIT and full CPU repack MISS -> guaranteed 0 drift!)
    struct DenseDesc {
        std::vector<std::string> names;
        Sm75Matrix* dst;
        bool force_fp16;
        int qmode;
        bool fwht32 = false;
    };
    struct VecDesc {
        std::string name;
        void** dst;
    };
    std::vector<DenseDesc> dense_descs;
    std::vector<VecDesc>   vec_descs;
    dense_descs.reserve(450);
    vec_descs.reserve(400);

    auto reg_vec = [&](const std::string& name, void** dst_ptr) {
        vec_descs.push_back({name, dst_ptr});
    };
    auto reg_mat_single = [&](const std::string& name, Sm75Matrix* dst, bool force_fp16, int qmode, bool fwht32 = false) {
        dense_descs.push_back({{name}, dst, force_fp16, qmode, fwht32});
    };
    auto reg_mat_concat = [&](std::vector<std::string> names, Sm75Matrix* dst, bool force_fp16, int qmode, bool fwht32 = false) {
        dense_descs.push_back({std::move(names), dst, force_fp16, qmode, fwht32});
    };

    const int hc_qmode = cfg_.w4_hc ? 1 : 0;
    const int dq_mode  = cfg_.dense_qmode;
    const int lm_qmode = cfg_.w4_lm ? 1 : ((cfg_.lm_bp && !cfg_.core_lm_head) ? 3 : 0);

    // Optional v7 Pillar 5: Load self-calibrated .imat file (Hessian diagonal + per-expert weight mass!)
    ImatrixData imat{};
    bool has_imat = false;
    uint64_t imat_hash = 0;
    if (!cfg_.moe_imatrix.empty()) {
        FILE* imf = std::fopen(cfg_.moe_imatrix.c_str(), "rb");
        if (!imf) { err = "Cannot open imatrix file: " + cfg_.moe_imatrix; return false; }
        bool rd_ok = (std::fread(&imat, sizeof(imat), 1, imf) == 1);
        std::fclose(imf);
        if (!rd_ok || imat.magic != ImatrixData::kMagic || imat.version != 1 || imat.n_tokens == 0) {
            err = "Invalid imatrix file: " + cfg_.moe_imatrix;
            return false;
        }
        has_imat = true;
        imat_hash = fnv1a_bytes(&imat, sizeof(imat));
        std::fprintf(stderr, "[qwen4-sm75] Loaded imatrix: %s (%llu cal tokens, hash=%016llx, hot_frac=%.2f)\n",
                     cfg_.moe_imatrix.c_str(), (unsigned long long)imat.n_tokens,
                     (unsigned long long)imat_hash, cfg_.hot_frac);
    }

    const uint32_t hot_pct = (uint32_t)std::clamp((int)std::lround(cfg_.hot_frac * 1000.0f), 0, 1000);
    const int n_hot_exp    = std::clamp((int)std::lround(cfg_.hot_frac * (float)N_EXP), 0, N_EXP);
    const int cold_pct     = std::clamp(cfg_.cold_exp_ram_pct, 0, 75);
    const int n_cold_exp   = (cold_pct > 0) ? std::clamp((N_EXP * cold_pct + 99) / 100, 1, N_EXP - 1) : 0;
    std::vector<uint64_t> h_gu_off(L * N_EXP, 0), h_dn_off(L * N_EXP, 0);
    std::vector<uint8_t>  h_gu_fmt(L * N_EXP, 0), h_dn_fmt(L * N_EXP, 0);
    std::vector<uint8_t>  is_ram_cold(L * N_EXP, 0);
    // v10 Pillar 0A: Global Cross-Layer Cold-Expert Allocation (-20~26% cold routing mass for same VRAM!)
    if (n_cold_exp > 0 && cfg_.global_cold_exp && has_imat) {
        struct ColdCand { int l; int e; double w_norm; double freq; };
        std::vector<ColdCand> cands;
        cands.reserve((size_t)L * N_EXP);
        for (int l = 0; l < L; ++l) {
            double lsum = 0.0;
            for (int e = 0; e < N_EXP; ++e) lsum += imat.exp_wsum[l][e];
            double inv = (lsum > 0.0) ? (1.0 / lsum) : 1.0;
            for (int e = 0; e < N_EXP; ++e) {
                ColdCand cc{l, e, (double)imat.exp_wsum[l][e] * inv, (double)imat.exp_freq[l][e]};
                cands.push_back(cc);
            }
        }
        std::stable_sort(cands.begin(), cands.end(), [](const ColdCand& a, const ColdCand& b) {
            if (a.w_norm != b.w_norm) return a.w_norm < b.w_norm;
            return a.freq < b.freq;
        });
        const int total_cold_budget = L * n_cold_exp;
        const int max_per_layer     = std::max(N_EXP / 2, std::min(N_EXP - 16, n_cold_exp + 32));
        int per_layer_cnt[L] = {};
        int picked = 0;
        for (const auto& c : cands) {
            if (picked >= total_cold_budget) break;
            if (per_layer_cnt[c.l] >= max_per_layer) continue;
            is_ram_cold[(size_t)c.l * N_EXP + c.e] = 1;
            per_layer_cnt[c.l]++;
            picked++;
        }
    }
    std::vector<size_t>   gu_file_off_tbl(L * N_EXP, 0), gu_exp_sz_tbl(L * N_EXP, 0), gu_dst_off_tbl(L * N_EXP, 0);
    std::vector<size_t>   dn_file_off_tbl(L * N_EXP, 0), dn_exp_sz_tbl(L * N_EXP, 0), dn_dst_off_tbl(L * N_EXP, 0);
    bool any_mixed_exp = false;
    const size_t iq3_gu_st = align256(sm75_matrix_bytes(Sm75Format::IQ3S, 2 * I_MOE, D));
    const size_t iq2_gu_st = align256(sm75_matrix_bytes(Sm75Format::IQ2S, 2 * I_MOE, D));
    const size_t iq3_dn_st = align256(sm75_matrix_bytes(Sm75Format::IQ3S, D, I_MOE));
    const size_t iq2_dn_st = align256(sm75_matrix_bytes(Sm75Format::IQ2S, D, I_MOE));

    int gdn_i = 0, qsa_i = 0;
    size_t tot_gu_bytes = 0, tot_dn_bytes = 0;
    size_t gu_layer_off[L] = {}, dn_layer_off[L] = {};
    size_t gu_layer_sz[L]  = {}, dn_layer_sz[L]  = {};
    size_t hot_gu_layer_off[L] = {}, hot_gu_layer_sz[L] = {};
    size_t hot_dn_layer_off[L] = {}, hot_dn_layer_sz[L] = {};
    size_t cold_gu_layer_off[L] = {}, cold_gu_layer_sz[L] = {};
    size_t cold_dn_layer_off[L] = {}, cold_dn_layer_sz[L] = {};
    size_t tot_hot_gu = 0, tot_hot_dn = 0, tot_cold_gu = 0, tot_cold_dn = 0;
    size_t max_gu_layer_sz = 0,  max_dn_layer_sz = 0;

    for (int l = 0; l < L; ++l) {
        LayerWeights& lw = layers_[l];
        std::string p = "blk." + std::to_string(l) + ".";
        lw.is_qsa = ((l % 4) == 3);
        if (lw.is_qsa) lw.qsa_idx = qsa_i++;
        else           lw.gdn_idx = gdn_i++;

        // HC attn & ffn (protected by default unless --w4-hc!)
        reg_vec(p + "hc_attn_norm.weight", (void**)&lw.hc_attn.d_norm);
        reg_mat_concat({p + "hc_attn_down.weight", p + "hc_attn_inject.weight"}, &lw.hc_attn.down_inj, false, hc_qmode);
        reg_mat_single(p + "hc_attn_up.weight", &lw.hc_attn.up, false, hc_qmode);

        reg_vec(p + "hc_ffn_norm.weight", (void**)&lw.hc_ffn.d_norm);
        reg_mat_concat({p + "hc_ffn_down.weight", p + "hc_ffn_inject.weight"}, &lw.hc_ffn.down_inj, false, hc_qmode);
        reg_mat_single(p + "hc_ffn_up.weight", &lw.hc_ffn.up, false, hc_qmode);

        if (!lw.is_qsa) {
            reg_mat_concat({p + "attn_qkv.weight", p + "attn_gate.weight"}, &lw.gdn_qkvz, false, dq_mode);
            reg_mat_concat({p + "ssm_alpha.weight", p + "ssm_beta.weight"}, &lw.gdn_ab, true, 0);
            reg_mat_single(p + "ssm_out.weight", &lw.gdn_out, false, dq_mode);
            reg_vec(p + "ssm_conv1d.weight", (void**)&lw.d_conv_w);
            reg_vec(p + "ssm_dt.bias", (void**)&lw.d_dt_bias);
            reg_vec(p + "ssm_a", (void**)&lw.d_ssm_a);
            reg_vec(p + "ssm_norm.weight", (void**)&lw.d_ssm_norm);
        } else {
            reg_mat_concat({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, &lw.qsa_qkv, false, dq_mode);
            reg_mat_single(p + "attn_output.weight", &lw.qsa_out, false, dq_mode);
            reg_vec(p + "attn_q_norm.weight", (void**)&lw.d_q_norm);
            reg_vec(p + "attn_k_norm.weight", (void**)&lw.d_k_norm);
        }

        // MoE router + shared expert (v8: if FWHT-32 is enabled on this mid layer, rotate shexp_gu into lossless Q8!)
        const int edge_n = std::clamp(cfg_.moe_edge_n, 0, L / 2);
        const bool is_mid_layer = (l >= edge_n && l < L - edge_n);
        lw.fwht_gu = cfg_.moe_fwht && is_mid_layer;
        lw.fwht_dn = cfg_.moe_fwht && is_mid_layer;
        reg_mat_concat({p + "ffn_gate_inp.weight", p + "ffn_gate_inp_shexp.weight"}, &lw.router_sh, true, 0);
        reg_mat_concat({p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight"}, &lw.shexp_gu, false, lw.fwht_gu ? 6 : dq_mode, lw.fwht_gu);
        reg_mat_single(p + "ffn_down_shexp.weight", &lw.shexp_dn, false, dq_mode);

        // Layer 1 PLE weights (always lossless FP16)
        if (l == 1) {
            reg_mat_concat({p + "ple_key.weight", p + "ple_value.weight"}, &ple_w_.kv_proj, true, 0);
            reg_vec(p + "ple_norm_key.weight", (void**)&ple_w_.d_norm_key);
            reg_vec(p + "ple_norm_query.weight", (void**)&ple_w_.d_norm_query);
            reg_vec(p + "ple_norm_conv.weight", (void**)&ple_w_.d_norm_conv);
            reg_vec(p + "ple_conv1d.weight", (void**)&ple_w_.d_conv_w);
        }

        // v6/v7/v8: Per-Layer / Per-Expert Heterogeneous MoE Precision Plan (+ optional H_32 FWHT rotation!)
        Sm75Format gu_f = Sm75Format::IQ4XS;
        Sm75Format dn_f = Sm75Format::Q4K;
        if (cfg_.moe_qmode == 1) {
            if (l >= 2 && l <= 37) { gu_f = Sm75Format::IQ3S; dn_f = Sm75Format::IQ3S; }
        } else if (cfg_.moe_qmode == 2) {
            if (is_mid_layer) { gu_f = Sm75Format::Q2K;  dn_f = Sm75Format::IQ3S; }
        } else if (cfg_.moe_qmode == 3) {
            if (is_mid_layer) { gu_f = Sm75Format::Q2K;  dn_f = Sm75Format::Q2K; }
        } else if (cfg_.moe_qmode == 4) {
            if (is_mid_layer) {
                if (n_hot_exp == 0)          { gu_f = Sm75Format::IQ2S; dn_f = Sm75Format::IQ2S; }
                else if (n_hot_exp >= N_EXP) { gu_f = Sm75Format::IQ3S; dn_f = Sm75Format::IQ3S; }
                else                         { gu_f = Sm75Format::MIXED_IQ3_IQ2; dn_f = Sm75Format::MIXED_IQ3_IQ2; }
            }
        } else if (cfg_.moe_qmode == 5) {
            if (is_mid_layer) { gu_f = Sm75Format::IQ2S; dn_f = Sm75Format::IQ3S; }
        } else if (cfg_.moe_qmode == 6) {
            if (is_mid_layer) {
                gu_f = (n_hot_exp == 0) ? Sm75Format::IQ2S : ((n_hot_exp >= N_EXP) ? Sm75Format::IQ3S : Sm75Format::MIXED_IQ3_IQ2);
                dn_f = Sm75Format::IQ3S;
            }
        }
        lw.exp_gu_fmt = gu_f;
        lw.exp_dn_fmt = dn_f;
        lw.d_exp_gu_off = nullptr; lw.d_exp_gu_fmt = nullptr;
        lw.d_exp_dn_off = nullptr; lw.d_exp_dn_fmt = nullptr;

        if (gu_f == Sm75Format::MIXED_IQ3_IQ2 || dn_f == Sm75Format::MIXED_IQ3_IQ2) {
            any_mixed_exp = true;
            int order[N_EXP];
            for (int e = 0; e < N_EXP; ++e) order[e] = e;
            if (has_imat) {
                std::stable_sort(order, order + N_EXP, [&](int a, int b) {
                    if (imat.exp_wsum[l][a] != imat.exp_wsum[l][b]) return imat.exp_wsum[l][a] > imat.exp_wsum[l][b];
                    return imat.exp_freq[l][a] > imat.exp_freq[l][b];
                });
            }
            uint8_t is_cold[N_EXP];
            for (int e = 0; e < N_EXP; ++e) is_cold[e] = 1;
            for (int r = 0; r < n_hot_exp; ++r) is_cold[order[r]] = 0; // Top hot_frac stay IQ3S!

            if (gu_f == Sm75Format::MIXED_IQ3_IQ2) {
                size_t cur = 0;
                for (int e = 0; e < N_EXP; ++e) {
                    h_gu_off[l * N_EXP + e] = cur;
                    h_gu_fmt[l * N_EXP + e] = is_cold[e];
                    cur += is_cold[e] ? iq2_gu_st : iq3_gu_st;
                }
                lw.exp_gu_stride = 0;
                gu_layer_sz[l]   = cur;
            } else {
                lw.exp_gu_stride = align256(sm75_matrix_bytes(gu_f, 2 * I_MOE, D));
                gu_layer_sz[l]   = (size_t)N_EXP * lw.exp_gu_stride;
            }
            if (dn_f == Sm75Format::MIXED_IQ3_IQ2) {
                size_t cur = 0;
                for (int e = 0; e < N_EXP; ++e) {
                    h_dn_off[l * N_EXP + e] = cur;
                    h_dn_fmt[l * N_EXP + e] = is_cold[e];
                    cur += is_cold[e] ? iq2_dn_st : iq3_dn_st;
                }
                lw.exp_dn_stride = 0;
                dn_layer_sz[l]   = cur;
            } else {
                lw.exp_dn_stride = align256(sm75_matrix_bytes(dn_f, D, I_MOE));
                dn_layer_sz[l]   = (size_t)N_EXP * lw.exp_dn_stride;
            }
        } else {
            lw.exp_gu_stride = align256(sm75_matrix_bytes(gu_f, 2 * I_MOE, D));
            lw.exp_dn_stride = align256(sm75_matrix_bytes(dn_f, D, I_MOE));
            gu_layer_sz[l]   = (size_t)N_EXP * lw.exp_gu_stride;
            dn_layer_sz[l]   = (size_t)N_EXP * lw.exp_dn_stride;
        }
        gu_layer_off[l]  = tot_gu_bytes; tot_gu_bytes += gu_layer_sz[l];
        dn_layer_off[l]  = tot_dn_bytes; tot_dn_bytes += dn_layer_sz[l];
        if (gu_layer_sz[l] > max_gu_layer_sz) max_gu_layer_sz = gu_layer_sz[l];
        if (dn_layer_sz[l] > max_dn_layer_sz) max_dn_layer_sz = dn_layer_sz[l];

        // v9/v10 Track I: Partition coldest experts into host RAM (per-layer fallback when global_cold_exp is off or no imatrix)
        if (n_cold_exp > 0 && !(cfg_.global_cold_exp && has_imat)) {
            int order[N_EXP];
            for (int e = 0; e < N_EXP; ++e) order[e] = e;
            if (has_imat) {
                std::stable_sort(order, order + N_EXP, [&](int a, int b) {
                    if (imat.exp_wsum[l][a] != imat.exp_wsum[l][b]) return imat.exp_wsum[l][a] > imat.exp_wsum[l][b];
                    return imat.exp_freq[l][a] > imat.exp_freq[l][b];
                });
            }
            for (int r = N_EXP - n_cold_exp; r < N_EXP; ++r) {
                is_ram_cold[l * N_EXP + order[r]] = 1;
            }
        }
        for (int e = 0; e < N_EXP; ++e) {
            const size_t idx = (size_t)l * N_EXP + e;
            const size_t f_gu_off = (gu_f == Sm75Format::MIXED_IQ3_IQ2) ? (size_t)h_gu_off[idx] : ((size_t)e * lw.exp_gu_stride);
            const size_t f_gu_sz  = (gu_f == Sm75Format::MIXED_IQ3_IQ2) ? (h_gu_fmt[idx] ? iq2_gu_st : iq3_gu_st) : lw.exp_gu_stride;
            const size_t f_dn_off = (dn_f == Sm75Format::MIXED_IQ3_IQ2) ? (size_t)h_dn_off[idx] : ((size_t)e * lw.exp_dn_stride);
            const size_t f_dn_sz  = (dn_f == Sm75Format::MIXED_IQ3_IQ2) ? (h_dn_fmt[idx] ? iq2_dn_st : iq3_dn_st) : lw.exp_dn_stride;
            gu_file_off_tbl[idx] = f_gu_off; gu_exp_sz_tbl[idx] = f_gu_sz;
            dn_file_off_tbl[idx] = f_dn_off; dn_exp_sz_tbl[idx] = f_dn_sz;
            if (is_ram_cold[idx]) {
                gu_dst_off_tbl[idx] = cold_gu_layer_sz[l]; cold_gu_layer_sz[l] += f_gu_sz;
                dn_dst_off_tbl[idx] = cold_dn_layer_sz[l]; cold_dn_layer_sz[l] += f_dn_sz;
            } else {
                gu_dst_off_tbl[idx] = hot_gu_layer_sz[l];  hot_gu_layer_sz[l]  += f_gu_sz;
                dn_dst_off_tbl[idx] = hot_dn_layer_sz[l];  hot_dn_layer_sz[l]  += f_dn_sz;
            }
        }
        hot_gu_layer_off[l]  = tot_hot_gu;  tot_hot_gu  += hot_gu_layer_sz[l];
        hot_dn_layer_off[l]  = tot_hot_dn;  tot_hot_dn  += hot_dn_layer_sz[l];
        cold_gu_layer_off[l] = tot_cold_gu; tot_cold_gu += cold_gu_layer_sz[l];
        cold_dn_layer_off[l] = tot_cold_dn; tot_cold_dn += cold_dn_layer_sz[l];
    }
    exp_gu_stride_ = layers_[0].exp_gu_stride;
    exp_dn_stride_ = layers_[0].exp_dn_stride;

    // Helper: allocate hot GPU slabs + optional mapped host UVA / v9.5 CPU AVX-VNNI cold slabs!
    const bool use_cpu_cold = (n_cold_exp > 0 && cfg_.cpu_cold_moe && cfg_.moe_qmode == 0);
    size_t gu_iq4_meta_off = 0, dn_q4k_meta_off = 0;
    sm75_matrix_bytes(Sm75Format::IQ4XS, 2 * I_MOE, D, nullptr, nullptr, nullptr, &gu_iq4_meta_off, nullptr);
    sm75_matrix_bytes(Sm75Format::Q4K,   D, I_MOE,     nullptr, nullptr, nullptr, &dn_q4k_meta_off, nullptr);

    auto alloc_exp_slabs_and_meta = [&]() -> bool {
        CK_RET(cudaMalloc(&d_exp_gu_all_, tot_hot_gu), "cudaMalloc experts GU");
        CK_RET(cudaMalloc(&d_exp_dn_all_, tot_hot_dn), "cudaMalloc experts DN");
        if (n_cold_exp > 0) {
            if (use_cpu_cold) {
                CK_RET(cudaHostAlloc(&h_cpu_mb_, sizeof(CpuMoeMailbox), cudaHostAllocMapped), "cudaHostAllocMapped cpu_mb");
                CK_RET(cudaHostGetDevicePointer(&d_cpu_mb_, h_cpu_mb_, 0), "cudaHostGetDevicePointer cpu_mb");
                std::memset(h_cpu_mb_, 0, sizeof(CpuMoeMailbox));
                CK_RET(cudaMalloc(&d_cpu_sync_, sizeof(GpuCpuSync)), "cudaMalloc cpu_sync");
                CK_RET(cudaMemset(d_cpu_sync_, 0, sizeof(GpuCpuSync)), "memset cpu_sync");
                CK_RET(cudaMalloc(&d_exp_is_cold_, (size_t)L * N_EXP), "cudaMalloc exp_is_cold");
                CK_RET(cudaMemcpy(d_exp_is_cold_, is_ram_cold.data(), (size_t)L * N_EXP, cudaMemcpyHostToDevice), "H2D exp_is_cold");
                if (!cpu_moe_.init(h_cpu_mb_, is_ram_cold, err)) return false;
            } else {
                CK_RET(cudaHostAlloc(&h_cold_exp_gu_, tot_cold_gu, cudaHostAllocMapped), "cudaHostAllocMapped cold GU");
                CK_RET(cudaHostAlloc(&h_cold_exp_dn_, tot_cold_dn, cudaHostAllocMapped), "cudaHostAllocMapped cold DN");
                CK_RET(cudaHostGetDevicePointer(&d_cold_exp_gu_uva_, h_cold_exp_gu_, 0), "cudaHostGetDevicePointer cold GU");
                CK_RET(cudaHostGetDevicePointer(&d_cold_exp_dn_uva_, h_cold_exp_dn_, 0), "cudaHostGetDevicePointer cold DN");
            }
            double cold_mass_sum = 0.0, tot_mass_sum = 0.0;
            for (int l = 0; l < L; ++l) {
                layers_[l].d_exp_gu_slab = d_exp_gu_all_ + hot_gu_layer_off[l];
                layers_[l].d_exp_dn_slab = d_exp_dn_all_ + hot_dn_layer_off[l];
                for (int e = 0; e < N_EXP; ++e) {
                    const size_t idx = (size_t)l * N_EXP + e;
                    if (has_imat) {
                        tot_mass_sum += imat.exp_wsum[l][e];
                        if (is_ram_cold[idx]) cold_mass_sum += imat.exp_wsum[l][e];
                    }
                    if (is_ram_cold[idx]) {
                        if (use_cpu_cold) {
                            h_gu_off[idx] = 0ULL; // GPU skips cold experts (exp_id < 0); executed on CPU!
                            h_dn_off[idx] = 0ULL;
                        } else {
                            const uint8_t* p_gu = d_cold_exp_gu_uva_ + cold_gu_layer_off[l] + gu_dst_off_tbl[idx];
                            const uint8_t* p_dn = d_cold_exp_dn_uva_ + cold_dn_layer_off[l] + dn_dst_off_tbl[idx];
                            h_gu_off[idx] = (uint64_t)((uintptr_t)p_gu - (uintptr_t)layers_[l].d_exp_gu_slab);
                            h_dn_off[idx] = (uint64_t)((uintptr_t)p_dn - (uintptr_t)layers_[l].d_exp_dn_slab);
                        }
                    } else {
                        h_gu_off[idx] = (uint64_t)gu_dst_off_tbl[idx];
                        h_dn_off[idx] = (uint64_t)dn_dst_off_tbl[idx];
                    }
                }
            }
            int min_cl = N_EXP, max_cl = 0;
            for (int l = 0; l < L; ++l) {
                int cl = 0;
                for (int e = 0; e < N_EXP; ++e) cl += is_ram_cold[(size_t)l * N_EXP + e];
                if (cl < min_cl) min_cl = cl;
                if (cl > max_cl) max_cl = cl;
            }
            double pct_mass = (tot_mass_sum > 0.0) ? (100.0 * cold_mass_sum / tot_mass_sum) : (100.0 * n_cold_exp / N_EXP);
            std::fprintf(stderr, "[qwen4-sm75] v10 Track I Cold-Expert %s (%s): avg %d/%d [min=%d max=%d] cold exp/layer in RAM (%.2f GiB saved, %.2f%% routing mass%s)\n",
                         use_cpu_cold ? "CPU-AVX-VNNI" : "GPU-UVA",
                         (cfg_.global_cold_exp && has_imat) ? "global" : "per-layer",
                         n_cold_exp, N_EXP, min_cl, max_cl, (tot_cold_gu + tot_cold_dn) / 1073741824.0, pct_mass,
                         has_imat ? " via imatrix" : " uniform");
        } else {
            for (int l = 0; l < L; ++l) {
                layers_[l].d_exp_gu_slab = d_exp_gu_all_ + gu_layer_off[l];
                layers_[l].d_exp_dn_slab = d_exp_dn_all_ + dn_layer_off[l];
            }
        }
        if (any_mixed_exp || n_cold_exp > 0) {
            size_t off_bytes = (size_t)L * N_EXP * sizeof(uint64_t);
            size_t fmt_bytes = (size_t)L * N_EXP * sizeof(uint8_t);
            size_t p_gu_off = 0;
            size_t p_dn_off = align256(p_gu_off + off_bytes);
            size_t p_gu_fmt = align256(p_dn_off + off_bytes);
            size_t p_dn_fmt = align256(p_gu_fmt + fmt_bytes);
            size_t meta_tot = align256(p_dn_fmt + fmt_bytes);
            CK_RET(cudaMalloc(&d_exp_meta_slab_, meta_tot), "cudaMalloc exp_meta_slab");
            CK_RET(cudaMemcpy(d_exp_meta_slab_ + p_gu_off, h_gu_off.data(), off_bytes, cudaMemcpyHostToDevice), "H2D gu_off");
            CK_RET(cudaMemcpy(d_exp_meta_slab_ + p_dn_off, h_dn_off.data(), off_bytes, cudaMemcpyHostToDevice), "H2D dn_off");
            CK_RET(cudaMemcpy(d_exp_meta_slab_ + p_gu_fmt, h_gu_fmt.data(), fmt_bytes, cudaMemcpyHostToDevice), "H2D gu_fmt");
            CK_RET(cudaMemcpy(d_exp_meta_slab_ + p_dn_fmt, h_dn_fmt.data(), fmt_bytes, cudaMemcpyHostToDevice), "H2D dn_fmt");
            for (int l = 0; l < L; ++l) {
                if (layers_[l].exp_gu_fmt == Sm75Format::MIXED_IQ3_IQ2 || n_cold_exp > 0) {
                    layers_[l].d_exp_gu_off = reinterpret_cast<uint64_t*>(d_exp_meta_slab_ + p_gu_off) + (size_t)l * N_EXP;
                }
                if (layers_[l].exp_gu_fmt == Sm75Format::MIXED_IQ3_IQ2) {
                    layers_[l].d_exp_gu_fmt = reinterpret_cast<uint8_t*>(d_exp_meta_slab_ + p_gu_fmt) + (size_t)l * N_EXP;
                }
                if (layers_[l].exp_dn_fmt == Sm75Format::MIXED_IQ3_IQ2 || n_cold_exp > 0) {
                    layers_[l].d_exp_dn_off = reinterpret_cast<uint64_t*>(d_exp_meta_slab_ + p_dn_off) + (size_t)l * N_EXP;
                }
                if (layers_[l].exp_dn_fmt == Sm75Format::MIXED_IQ3_IQ2) {
                    layers_[l].d_exp_dn_fmt = reinterpret_cast<uint8_t*>(d_exp_meta_slab_ + p_dn_fmt) + (size_t)l * N_EXP;
                }
            }
        }
        return true;
    };

    // Helper: route a layer's repacked GU/DN blob into hot GPU slab + cold CPU AVX-VNNI (or GPU UVA) slab!
    std::vector<uint8_t> hot_stage_gu, hot_stage_dn;
    auto upload_layer_experts = [&](int l, const uint8_t* src_gu, const uint8_t* src_dn) -> bool {
        if (n_cold_exp == 0) {
            CK_RET(cudaMemcpy(layers_[l].d_exp_gu_slab, src_gu, gu_layer_sz[l], cudaMemcpyHostToDevice), "H2D exp_gu");
            CK_RET(cudaMemcpy(layers_[l].d_exp_dn_slab, src_dn, dn_layer_sz[l], cudaMemcpyHostToDevice), "H2D exp_dn");
            return true;
        }
        hot_stage_gu.resize(hot_gu_layer_sz[l]);
        hot_stage_dn.resize(hot_dn_layer_sz[l]);
        std::vector<int> cold_e_list;
        cold_e_list.reserve(n_cold_exp);
        for (int e = 0; e < N_EXP; ++e) {
            const size_t idx = (size_t)l * N_EXP + e;
            const uint8_t* sg = src_gu + gu_file_off_tbl[idx];
            const uint8_t* sd = src_dn + dn_file_off_tbl[idx];
            if (is_ram_cold[idx]) {
                if (use_cpu_cold) {
                    cold_e_list.push_back(e);
                } else {
                    std::memcpy(h_cold_exp_gu_ + cold_gu_layer_off[l] + gu_dst_off_tbl[idx], sg, gu_exp_sz_tbl[idx]);
                    std::memcpy(h_cold_exp_dn_ + cold_dn_layer_off[l] + dn_dst_off_tbl[idx], sd, dn_exp_sz_tbl[idx]);
                }
            } else {
                std::memcpy(hot_stage_gu.data() + gu_dst_off_tbl[idx], sg, gu_exp_sz_tbl[idx]);
                std::memcpy(hot_stage_dn.data() + dn_dst_off_tbl[idx], sd, dn_exp_sz_tbl[idx]);
            }
        }
        if (use_cpu_cold && !cold_e_list.empty()) {
            const int nt = std::min<int>(8, (int)cold_e_list.size());
            std::vector<std::thread> ths;
            ths.reserve(nt);
            for (int ti = 0; ti < nt; ++ti) {
                ths.emplace_back([&, ti]() {
                    for (size_t k = (size_t)ti; k < cold_e_list.size(); k += (size_t)nt) {
                        const int e = cold_e_list[k];
                        const size_t idx = (size_t)l * N_EXP + e;
                        cpu_moe_.ingest_cold_expert(l, e, src_gu + gu_file_off_tbl[idx], gu_iq4_meta_off,
                                                    src_dn + dn_file_off_tbl[idx], dn_q4k_meta_off);
                    }
                });
            }
            for (auto& th : ths) th.join();
        }
        CK_RET(cudaMemcpy(layers_[l].d_exp_gu_slab, hot_stage_gu.data(), hot_gu_layer_sz[l], cudaMemcpyHostToDevice), "H2D hot exp_gu");
        CK_RET(cudaMemcpy(layers_[l].d_exp_dn_slab, hot_stage_dn.data(), hot_dn_layer_sz[l], cudaMemcpyHostToDevice), "H2D hot exp_dn");
        return true;
    };

    // Output HC (always lossless!) & LM Head (protected by default unless --w4-lm!)
    reg_vec("output_hc_norm.weight", (void**)&out_hc_.d_norm);
    reg_mat_single("output_hc_down.weight", &out_hc_.down_inj, false, 0);
    reg_mat_single("output_hc_up.weight", &out_hc_.up, false, 0);
    reg_mat_single("output.weight", &lm_head_, false, lm_qmode);

    // 4a. v6/v7/v8 Persistent .sm75cache fast-load path (supports legacy C1 & v7/v8 C2 with imatrix+hot_frac+fwht!)
    bool loaded_from_cache = false;
    std::string cache_path;
    const uint64_t trunk_file_sz = get_file_size64(cfg_.trunk_gguf);
    const uint32_t fwht_flags = (cfg_.moe_fwht ? 1u : 0u) | ((uint32_t)std::clamp(cfg_.moe_edge_n, 0, L / 2) << 4);
    const bool use_imat_for_quant = (has_imat && cfg_.moe_qmode > 0);
    const bool use_cache_v2 = (use_imat_for_quant || cfg_.moe_qmode >= 4 || cfg_.moe_fwht || cfg_.moe_edge_n != 4);
    if (!cfg_.cache_dir.empty()) {
        std::string sep = (cfg_.cache_dir.back() == '/' || cfg_.cache_dir.back() == '\\') ? "" : "/";
        char im_buf[64] = {};
        if (use_cache_v2) {
            if (cfg_.moe_fwht || cfg_.moe_edge_n != 4) {
                std::snprintf(im_buf, sizeof(im_buf), "_im%08x_hf%u_fw%u", (uint32_t)(imat_hash & 0xFFFFFFFFu), hot_pct, fwht_flags);
            } else {
                std::snprintf(im_buf, sizeof(im_buf), "_im%08x_hf%u", (uint32_t)(imat_hash & 0xFFFFFFFFu), hot_pct);
            }
        }
        cache_path = cfg_.cache_dir + sep + (use_cache_v2 ? "q4sm75_v7_dq" : "q4sm75_v6_dq") + std::to_string(dq_mode)
                   + "_hc" + std::to_string(hc_qmode) + "_lm" + std::to_string(lm_qmode)
                   + "_mq" + std::to_string(cfg_.moe_qmode) + im_buf + ".sm75cache";
        uint64_t actual_sz = get_file_size64(cache_path);
        if (actual_sz > sizeof(Sm75CacheHeader)) {
            FILE* cf = std::fopen(cache_path.c_str(), "rb");
            if (cf) {
                Sm75CacheHeader hdr{};
                bool hdr_ok = (std::fread(&hdr, sizeof(hdr), 1, cf) == 1)
                           && (use_cache_v2 ? (std::memcmp(hdr.magic, "Q4SM75C2", 8) == 0 && hdr.version == 2)
                                            : (std::memcmp(hdr.magic, "Q4SM75C1", 8) == 0 && hdr.version == 1))
                           && (hdr.n_mats == dense_descs.size())
                           && (hdr.n_f32s == vec_descs.size())
                           && (hdr.moe_qmode == (uint32_t)cfg_.moe_qmode)
                           && (hdr.trunk_size == trunk_file_sz)
                           && (hdr.tot_gu_bytes == tot_gu_bytes)
                           && (hdr.tot_dn_bytes == tot_dn_bytes)
                           && (hdr.total_file_bytes == actual_sz);
                if (hdr_ok && use_cache_v2) {
                    Sm75CacheV2Ext ext{};
                    hdr_ok = (std::fread(&ext, sizeof(ext), 1, cf) == 1)
                          && (ext.imat_hash == imat_hash)
                          && (ext.hot_pct == hot_pct)
                          && (ext.reserved == (cfg_.moe_fwht || cfg_.moe_edge_n != 4 ? fwht_flags : 0u));
                }
                if (hdr_ok) {
                    std::vector<Sm75CacheMatEntry> m_entries(hdr.n_mats);
                    std::vector<uint64_t> f32_offs(hdr.n_f32s);
                    bool meta_ok = (std::fread(m_entries.data(), sizeof(Sm75CacheMatEntry), hdr.n_mats, cf) == hdr.n_mats)
                                && (std::fread(f32_offs.data(), sizeof(uint64_t), hdr.n_f32s, cf) == hdr.n_f32s);
                    if (meta_ok) {
                        auto t_c0 = std::chrono::steady_clock::now();
                        CK_RET(cudaMalloc(&d_dense_slab_, (size_t)hdr.dense_bytes), "cudaMalloc dense_slab cache");
                        CK_RET(cudaMalloc(&d_f32_slab_,   (size_t)hdr.f32_bytes),   "cudaMalloc f32_slab cache");
                        if (!alloc_exp_slabs_and_meta()) { std::fclose(cf); return false; }

                        for (uint32_t i = 0; i < hdr.n_mats; ++i) {
                            const auto& e = m_entries[i];
                            uint8_t* base = d_dense_slab_ + (size_t)e.off;
                            Sm75Matrix m;
                            m.fmt = (Sm75Format)e.fmt;
                            m.M = e.M; m.M_pad = e.M_pad; m.K = e.K;
                            m.d_qs = base;
                            m.d_qh = e.qh_bytes ? (base + (size_t)e.qh_off) : nullptr;
                            m.d_meta = e.meta_bytes ? (base + (size_t)e.meta_off) : nullptr;
                            m.total_bytes = (size_t)e.total_bytes;
                            *dense_descs[i].dst = m;
                        }
                        for (uint32_t i = 0; i < hdr.n_f32s; ++i) {
                            *vec_descs[i].dst = d_f32_slab_ + (size_t)f32_offs[i];
                        }

                        // Double-buffered 32 MiB pinned host staging -> overlapped NVMe read + PCIe H2D!
                        constexpr size_t kChunk = 32u * 1024u * 1024u;
                        uint8_t* hbuf[2] = {nullptr, nullptr};
                        cudaStream_t cs_up = nullptr;
                        cudaEvent_t ev_buf[2] = {nullptr, nullptr};
                        CK_RET(cudaHostAlloc(&hbuf[0], kChunk, cudaHostAllocDefault), "cache pin 0");
                        CK_RET(cudaHostAlloc(&hbuf[1], kChunk, cudaHostAllocDefault), "cache pin 1");
                        CK_RET(cudaStreamCreateWithFlags(&cs_up, cudaStreamNonBlocking), "cache stream");
                        CK_RET(cudaEventCreateWithFlags(&ev_buf[0], cudaEventDisableTiming), "cache ev0");
                        CK_RET(cudaEventCreateWithFlags(&ev_buf[1], cudaEventDisableTiming), "cache ev1");
                        bool ev_rec[2] = {false, false};
                        int bi = 0;
                        bool stream_ok = true;
                        auto stream_slab = [&](uint8_t* d_dst, size_t nbytes) {
                            size_t off = 0;
                            while (off < nbytes && stream_ok) {
                                size_t n = std::min(kChunk, nbytes - off);
                                if (ev_rec[bi]) cudaEventSynchronize(ev_buf[bi]);
                                if (std::fread(hbuf[bi], 1, n, cf) != n) { stream_ok = false; break; }
                                cudaMemcpyAsync(d_dst + off, hbuf[bi], n, cudaMemcpyHostToDevice, cs_up);
                                cudaEventRecord(ev_buf[bi], cs_up);
                                ev_rec[bi] = true;
                                bi ^= 1;
                                off += n;
                            }
                        };

                        stream_slab(d_dense_slab_, (size_t)hdr.dense_bytes);
                        stream_slab(d_f32_slab_,   (size_t)hdr.f32_bytes);
                        if (n_cold_exp == 0) {
                            for (int l = 0; l < L && stream_ok; ++l) {
                                stream_slab(layers_[l].d_exp_gu_slab, gu_layer_sz[l]);
                                stream_slab(layers_[l].d_exp_dn_slab, dn_layer_sz[l]);
                            }
                        } else {
                            cudaStreamSynchronize(cs_up);
                            std::vector<uint8_t> c_gu(max_gu_layer_sz), c_dn(max_dn_layer_sz);
                            for (int l = 0; l < L && stream_ok; ++l) {
                                if (std::fread(c_gu.data(), 1, gu_layer_sz[l], cf) != gu_layer_sz[l] ||
                                    std::fread(c_dn.data(), 1, dn_layer_sz[l], cf) != dn_layer_sz[l]) {
                                    stream_ok = false; break;
                                }
                                if (!upload_layer_experts(l, c_gu.data(), c_dn.data())) { stream_ok = false; break; }
                            }
                        }
                        cudaStreamSynchronize(cs_up);
                        cudaEventDestroy(ev_buf[0]); cudaEventDestroy(ev_buf[1]);
                        cudaStreamDestroy(cs_up);
                        cudaFreeHost(hbuf[0]); cudaFreeHost(hbuf[1]);

                        if (stream_ok) {
                            loaded_from_cache = true;
                            double t_cs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_c0).count();
                            double gib = (hdr.dense_bytes + hdr.f32_bytes + tot_gu_bytes + tot_dn_bytes) / 1073741824.0;
                            std::fprintf(stderr, "[qwen4-sm75] Loaded repacked GPU weights from .sm75cache (%.2f GiB) in %.2f s (%.2f GB/s)!\n",
                                         gib, t_cs, (gib * 1.073741824) / std::max(t_cs, 1e-3));
                        } else {
                            cudaFree(d_dense_slab_); d_dense_slab_ = nullptr;
                            cudaFree(d_f32_slab_);   d_f32_slab_ = nullptr;
                            cudaFree(d_exp_gu_all_); d_exp_gu_all_ = nullptr;
                            cudaFree(d_exp_dn_all_); d_exp_dn_all_ = nullptr;
                            if (d_exp_meta_slab_) { cudaFree(d_exp_meta_slab_); d_exp_meta_slab_ = nullptr; }
                            if (h_cold_exp_gu_) { cudaFreeHost(h_cold_exp_gu_); h_cold_exp_gu_ = nullptr; d_cold_exp_gu_uva_ = nullptr; }
                            if (h_cold_exp_dn_) { cudaFreeHost(h_cold_exp_dn_); h_cold_exp_dn_ = nullptr; d_cold_exp_dn_uva_ = nullptr; }
                        }
                    }
                }
                std::fclose(cf);
            }
        }
    }

    if (!loaded_from_cache) {
        // 4b. Cache MISS: Read & Parallel-Repack all dense matrices & F32/F16 vectors
        auto t_dense0 = std::chrono::steady_clock::now();
        struct DenseJob {
            Sm75Matrix* dst;
            uint32_t ty;
            int K;
            bool force_fp16;
            int qmode;
            bool fwht32;
            std::vector<std::vector<uint8_t>> raws;
            std::vector<int> Ms;
        };
        struct PendingMat { Sm75Matrix* dst; RepackedMatrixHost host; size_t off; };
        struct PendingF32 { void** dst; std::vector<uint8_t> data; size_t off; };
        std::vector<DenseJob> jobs;
        std::vector<PendingF32> p_f32s;
        jobs.reserve(dense_descs.size());
        p_f32s.reserve(vec_descs.size());

        auto read_raw = [&](const std::string& name, std::vector<uint8_t>& out, uint32_t& type, int& M, int& K) -> bool {
            const GgufTensor* t = gf.find_tensor(name);
            if (!t) { err = "Missing tensor: " + name; return false; }
            type = t->type;
            K = (int)t->dims[0];
            M = (t->n_dims >= 2) ? (int)t->dims[1] : 1;
            out.resize((size_t)t->nbytes());
            if (!gf.read_tensor(*t, out.data())) { err = "Read failed: " + name; return false; }
            return true;
        };

        for (const auto& vd : vec_descs) {
            const GgufTensor* t = gf.find_tensor(vd.name);
            if (!t) { err = "Missing vector: " + vd.name; return false; }
            std::vector<uint8_t> buf((size_t)t->nbytes());
            if (!gf.read_tensor(*t, buf.data())) { err = "Read failed: " + vd.name; return false; }
            p_f32s.push_back({vd.dst, std::move(buf), 0});
        }
        for (const auto& dd : dense_descs) {
            DenseJob j; j.dst = dd.dst; j.force_fp16 = dd.force_fp16; j.qmode = dd.qmode; j.fwht32 = dd.fwht32;
            j.raws.resize(dd.names.size()); j.Ms.resize(dd.names.size());
            for (size_t i = 0; i < dd.names.size(); ++i) {
                uint32_t ty; int M, K;
                if (!read_raw(dd.names[i], j.raws[i], ty, M, K)) return false;
                if (i == 0) { j.ty = ty; j.K = K; }
                else if (ty != j.ty || K != j.K) { err = "Concat type/K mismatch on " + dd.names[i]; return false; }
                j.Ms[i] = M;
            }
            jobs.push_back(std::move(j));
        }

        const int nthreads_d = std::min<int>(16, std::max<int>(4, (int)std::thread::hardware_concurrency()));
        std::vector<PendingMat> p_mats(jobs.size());
        std::atomic<size_t> next_job{0};
        {
            std::vector<std::thread> workers;
            for (int ti = 0; ti < nthreads_d; ++ti) {
                workers.emplace_back([&]() {
                    while (true) {
                        size_t idx = next_job.fetch_add(1);
                        if (idx >= jobs.size()) break;
                        DenseJob& j = jobs[idx];
                        RepackedMatrixHost h;
                        if (j.raws.size() == 1) {
                            repack_ggml_to_sm75(j.ty, j.raws[0].data(), j.Ms[0], j.K, h, j.force_fp16, j.qmode, j.fwht32);
                        } else if (j.force_fp16) {
                            int M_tot = 0; for (int m : j.Ms) M_tot += m;
                            std::vector<uint8_t> merged;
                            size_t tot_b = 0; for (auto& r : j.raws) tot_b += r.size();
                            merged.reserve(tot_b);
                            for (auto& r : j.raws) merged.insert(merged.end(), r.begin(), r.end());
                            repack_ggml_to_sm75(j.ty, merged.data(), M_tot, j.K, h, true, 0, false);
                        } else {
                            std::vector<const uint8_t*> ptrs(j.raws.size());
                            for (size_t k = 0; k < j.raws.size(); ++k) ptrs[k] = j.raws[k].data();
                            repack_ggml_concat_to_sm75(j.ty, ptrs, j.Ms, j.K, h, j.qmode, j.fwht32);
                        }
                        j.raws.clear(); j.raws.shrink_to_fit();
                        p_mats[idx] = {j.dst, std::move(h), 0};
                    }
                });
            }
            for (auto& w : workers) w.join();
        }
        jobs.clear(); jobs.shrink_to_fit();

        size_t dense_bytes = 0;
        for (auto& pm : p_mats) { pm.off = dense_bytes; dense_bytes = align256(dense_bytes + pm.host.blob.size()); }
        size_t f32_bytes = 0;
        for (auto& pf : p_f32s) { pf.off = f32_bytes; f32_bytes = align256(f32_bytes + pf.data.size()); }

        // Optional cache writer (atomic .tmp -> .sm75cache rename after final layer!)
        FILE* cf_out = nullptr;
        std::string cache_tmp;
        bool cache_write_ok = false;
        if (!cache_path.empty()) {
            mkdir_p_simple(cfg_.cache_dir);
            cache_tmp = cache_path + ".tmp";
            cf_out = std::fopen(cache_tmp.c_str(), "wb");
            if (cf_out) {
                Sm75CacheHeader hdr{};
                std::memcpy(hdr.magic, use_cache_v2 ? "Q4SM75C2" : "Q4SM75C1", 8);
                hdr.version = use_cache_v2 ? 2 : 1;
                hdr.n_mats = (uint32_t)p_mats.size();
                hdr.n_f32s = (uint32_t)p_f32s.size();
                hdr.moe_qmode = (uint32_t)cfg_.moe_qmode;
                hdr.trunk_size = trunk_file_sz;
                hdr.dense_bytes = dense_bytes;
                hdr.f32_bytes = f32_bytes;
                hdr.tot_gu_bytes = tot_gu_bytes;
                hdr.tot_dn_bytes = tot_dn_bytes;
                hdr.total_file_bytes = sizeof(hdr)
                    + (use_cache_v2 ? sizeof(Sm75CacheV2Ext) : 0)
                    + (uint64_t)p_mats.size() * sizeof(Sm75CacheMatEntry)
                    + (uint64_t)p_f32s.size() * sizeof(uint64_t)
                    + dense_bytes + f32_bytes + tot_gu_bytes + tot_dn_bytes;
                cache_write_ok = (std::fwrite(&hdr, sizeof(hdr), 1, cf_out) == 1);
                if (cache_write_ok && use_cache_v2) {
                    Sm75CacheV2Ext ext{imat_hash, hot_pct, (cfg_.moe_fwht || cfg_.moe_edge_n != 4 ? fwht_flags : 0u)};
                    cache_write_ok = (std::fwrite(&ext, sizeof(ext), 1, cf_out) == 1);
                }
                for (size_t i = 0; i < p_mats.size() && cache_write_ok; ++i) {
                    const auto& pm = p_mats[i];
                    Sm75CacheMatEntry e{};
                    e.fmt = (uint32_t)pm.host.fmt;
                    e.M = pm.host.M; e.M_pad = pm.host.M_pad; e.K = pm.host.K;
                    e.off = pm.off;
                    e.qh_off = pm.host.qh_off; e.qh_bytes = pm.host.qh_bytes;
                    e.meta_off = pm.host.meta_off; e.meta_bytes = pm.host.meta_bytes;
                    e.total_bytes = pm.host.blob.size();
                    cache_write_ok = (std::fwrite(&e, sizeof(e), 1, cf_out) == 1);
                }
                for (size_t i = 0; i < p_f32s.size() && cache_write_ok; ++i) {
                    uint64_t off64 = p_f32s[i].off;
                    cache_write_ok = (std::fwrite(&off64, sizeof(off64), 1, cf_out) == 1);
                }
            }
        }

        CK_RET(cudaMalloc(&d_dense_slab_, dense_bytes), "cudaMalloc dense_slab");
        CK_RET(cudaMalloc(&d_f32_slab_, f32_bytes), "cudaMalloc f32_slab");
        for (auto& pm : p_mats) {
            CK_RET(cudaMemcpy(d_dense_slab_ + pm.off, pm.host.blob.data(), pm.host.blob.size(), cudaMemcpyHostToDevice), "H2D dense");
            if (cf_out && cache_write_ok) {
                cache_write_ok = write_all_padded(cf_out, pm.host.blob.data(), pm.host.blob.size(), align256(pm.host.blob.size()));
            }
            *pm.dst = bind_sm75_matrix(pm.host, d_dense_slab_ + pm.off);
            pm.host.blob.clear(); pm.host.blob.shrink_to_fit();
        }
        for (auto& pf : p_f32s) {
            CK_RET(cudaMemcpy(d_f32_slab_ + pf.off, pf.data.data(), pf.data.size(), cudaMemcpyHostToDevice), "H2D f32");
            if (cf_out && cache_write_ok) {
                cache_write_ok = write_all_padded(cf_out, pf.data.data(), pf.data.size(), align256(pf.data.size()));
            }
            *pf.dst = d_f32_slab_ + pf.off;
        }
        double t_dense_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dense0).count();
        std::fprintf(stderr, "[qwen4-sm75] Dense + LM Head repacked & uploaded: %.1f MiB in %.2f s\n",
                     (dense_bytes + f32_bytes) / 1048576.0, t_dense_s);

        // 5. Load & Repack ALL 10,240 MoE Routed Experts (hot in GPU VRAM + optional cold in UVA pinned RAM!)
        auto t_moe0 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[qwen4-sm75] Allocating 10,240 experts: GPU=%.2f GiB (GU=%.2f + DN=%.2f) + ColdRAM=%.2f GiB...\n",
                     (tot_hot_gu + tot_hot_dn) / 1073741824.0, tot_hot_gu / 1073741824.0, tot_hot_dn / 1073741824.0,
                     (tot_cold_gu + tot_cold_dn) / 1073741824.0);
        if (!alloc_exp_slabs_and_meta()) {
            if (cf_out) { std::fclose(cf_out); std::remove(cache_tmp.c_str()); }
            return false;
        }

        std::vector<uint8_t> raw_g, raw_u, raw_d;
        std::vector<uint8_t> stage_gu(max_gu_layer_sz);
        std::vector<uint8_t> stage_dn(max_dn_layer_sz);
        const int nthreads = std::min<int>(16, std::max<int>(4, (int)std::thread::hardware_concurrency()));

        for (int l = 0; l < L; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            const GgufTensor* tg = gf.find_tensor(p + "ffn_gate_exps.weight");
            const GgufTensor* tu = gf.find_tensor(p + "ffn_up_exps.weight");
            const GgufTensor* td = gf.find_tensor(p + "ffn_down_exps.weight");
            if (!tg || !tu || !td) {
                if (cf_out) { std::fclose(cf_out); std::remove(cache_tmp.c_str()); }
                err = "Missing MoE expert tensors at layer " + std::to_string(l);
                return false;
            }

            raw_g.resize((size_t)tg->nbytes());
            raw_u.resize((size_t)tu->nbytes());
            raw_d.resize((size_t)td->nbytes());
            if (!gf.read_tensor(*tg, raw_g.data()) || !gf.read_tensor(*tu, raw_u.data()) || !gf.read_tensor(*td, raw_d.data())) {
                if (cf_out) { std::fclose(cf_out); std::remove(cache_tmp.c_str()); }
                err = "Failed reading MoE experts at layer " + std::to_string(l);
                return false;
            }
            const size_t eg_sz = raw_g.size() / N_EXP;
            const size_t eu_sz = raw_u.size() / N_EXP;
            const size_t ed_sz = raw_d.size() / N_EXP;
            const Sm75Format gu_f = layers_[l].exp_gu_fmt;
            const Sm75Format dn_f = layers_[l].exp_dn_fmt;
            const size_t gu_st    = layers_[l].exp_gu_stride;
            const size_t dn_st    = layers_[l].exp_dn_stride;
            const float* h_gu_l   = use_imat_for_quant ? imat.h_gu[l] : nullptr;
            const float* h_dn_l   = use_imat_for_quant ? imat.h_dn[l] : nullptr;

            std::vector<std::thread> workers;
            for (int ti = 0; ti < nthreads; ++ti) {
                workers.emplace_back([&, ti]() {
                    for (int e = ti; e < N_EXP; e += nthreads) {
                        Sm75Format ef_gu = (gu_f == Sm75Format::MIXED_IQ3_IQ2)
                                         ? (h_gu_fmt[l * N_EXP + e] ? Sm75Format::IQ2S : Sm75Format::IQ3S) : gu_f;
                        Sm75Format ef_dn = (dn_f == Sm75Format::MIXED_IQ3_IQ2)
                                         ? (h_dn_fmt[l * N_EXP + e] ? Sm75Format::IQ2S : Sm75Format::IQ3S) : dn_f;
                        size_t off_gu = gu_file_off_tbl[l * N_EXP + e];
                        size_t off_dn = dn_file_off_tbl[l * N_EXP + e];
                        repack_expert_gu_into(tg->type, raw_g.data() + (size_t)e * eg_sz,
                                              raw_u.data() + (size_t)e * eu_sz,
                                              I_MOE, D, stage_gu.data() + off_gu, ef_gu, h_gu_l, layers_[l].fwht_gu);
                        repack_ggml_into(td->type, raw_d.data() + (size_t)e * ed_sz,
                                         D, I_MOE, stage_dn.data() + off_dn, ef_dn, h_dn_l, layers_[l].fwht_dn);
                    }
                });
            }
            for (auto& w : workers) w.join();

            if (!upload_layer_experts(l, stage_gu.data(), stage_dn.data())) {
                if (cf_out) { std::fclose(cf_out); std::remove(cache_tmp.c_str()); }
                return false;
            }
            if (cf_out && cache_write_ok) {
                cache_write_ok = (std::fwrite(stage_gu.data(), 1, gu_layer_sz[l], cf_out) == gu_layer_sz[l])
                              && (std::fwrite(stage_dn.data(), 1, dn_layer_sz[l], cf_out) == dn_layer_sz[l]);
            }
            if ((l + 1) % 10 == 0) {
                std::fprintf(stderr, "[qwen4-sm75]   Repacked & uploaded experts %d/%d layers...\n", l + 1, L);
            }
        }
        double t_moe_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_moe0).count();
        std::fprintf(stderr, "[qwen4-sm75] All 10,240 experts 100%% GPU-resident in %.2f s!\n", t_moe_s);

        if (cf_out) {
            std::fclose(cf_out);
            if (cache_write_ok) {
                std::remove(cache_path.c_str());
                if (std::rename(cache_tmp.c_str(), cache_path.c_str()) == 0) {
                    double gib = get_file_size64(cache_path) / 1073741824.0;
                    std::fprintf(stderr, "[qwen4-sm75] Saved persistent .sm75cache: %s (%.2f GiB)\n", cache_path.c_str(), gib);
                } else {
                    std::remove(cache_tmp.c_str());
                }
            } else {
                std::remove(cache_tmp.c_str());
                std::fprintf(stderr, "[qwen4-sm75] WARNING: failed writing .sm75cache (disk full or permissions)\n");
            }
        }
    }

    // Start persistent 8-P-core AVX-VNNI workers once all cold experts are loaded (cache hit or miss!)
    if (use_cpu_cold) cpu_moe_.start_workers();

    // 6. Allocate GDN states, QSA KV cache, PLE history, and compact scratch slab
    const size_t gdn_state_bytes = (size_t)GDN_S * GDN_HV * GDN_S * (cfg_.gdn_fp16 ? sizeof(half) : sizeof(float));
    for (int i = 0; i < N_GDN; ++i) {
        CK_RET(cudaMalloc(&d_gdn_states_[i], gdn_state_bytes), "gdn_state");
        CK_RET(cudaMalloc(&d_gdn_convs_[i],  (size_t)HD * 3 * 4), "gdn_conv");
        CK_RET(cudaMalloc(&d_gdn_qkvz_sav_[i], (size_t)MAX_T * 12288 * 4), "gdn_qkvz_sav");
        CK_RET(cudaMalloc(&d_gdn_qkv_sav_[i],  (size_t)MAX_T * HD * 4), "gdn_qkv_sav");
        CK_RET(cudaMalloc(&d_gdn_gate_sav_[i], (size_t)MAX_T * GDN_HV * 4), "gdn_gate_sav");
        CK_RET(cudaMalloc(&d_gdn_beta_sav_[i], (size_t)MAX_T * GDN_HV * 4), "gdn_beta_sav");
    }
    CK_RET(cudaMalloc(&d_ptr_conv_hists_, N_GDN * sizeof(float*)), "ptr_arr");
    CK_RET(cudaMalloc(&d_ptr_qkvz_sav_,   N_GDN * sizeof(float*)), "ptr_arr");
    CK_RET(cudaMalloc(&d_ptr_states_,     N_GDN * sizeof(void*)),  "ptr_arr");
    CK_RET(cudaMalloc(&d_ptr_qkv_sav_,    N_GDN * sizeof(float*)), "ptr_arr");
    CK_RET(cudaMalloc(&d_ptr_gate_sav_,   N_GDN * sizeof(float*)), "ptr_arr");
    CK_RET(cudaMalloc(&d_ptr_beta_sav_,   N_GDN * sizeof(float*)), "ptr_arr");
    CK_RET(cudaMemcpy(d_ptr_conv_hists_, d_gdn_convs_,    N_GDN * sizeof(float*), cudaMemcpyHostToDevice), "ptr H2D");
    CK_RET(cudaMemcpy(d_ptr_qkvz_sav_,   d_gdn_qkvz_sav_, N_GDN * sizeof(float*), cudaMemcpyHostToDevice), "ptr H2D");
    CK_RET(cudaMemcpy(d_ptr_states_,     d_gdn_states_,   N_GDN * sizeof(void*),  cudaMemcpyHostToDevice), "ptr H2D");
    CK_RET(cudaMemcpy(d_ptr_qkv_sav_,    d_gdn_qkv_sav_,  N_GDN * sizeof(float*), cudaMemcpyHostToDevice), "ptr H2D");
    CK_RET(cudaMemcpy(d_ptr_gate_sav_,   d_gdn_gate_sav_, N_GDN * sizeof(float*), cudaMemcpyHostToDevice), "ptr H2D");
    CK_RET(cudaMemcpy(d_ptr_beta_sav_,   d_gdn_beta_sav_, N_GDN * sizeof(float*), cudaMemcpyHostToDevice), "ptr H2D");

    // v11 Pillar 0: VRAM-aware Tiered KV & Auto Quest resolution (AFTER weights are loaded!)
    // Keeps Crazy 262K/512K 100% GPU-resident with 0 PCIe DMA while keeping Lossless 262K cold_ram=0%!
    size_t vfree_pre_kv = 0, vtot_pre_kv = 0;
    cudaMemGetInfo(&vfree_pre_kv, &vtot_pre_kv);
    vfree_pre_kv = effective_vram_free();
    const size_t full_kv_tot = 2ULL * N_QSA * qsa_kv_total_bytes(cfg_.max_ctx, QSA_NKV, QSA_HD, cfg_.kv_qmode);
    const size_t env_tot_est = (cfg_.kv_qmode == 1)
                                   ? (2ULL * N_QSA * (size_t)((cfg_.max_ctx + 63) / 64) * QSA_NKV * QSA_ENV_BLK_BYTES)
                                   : 0ULL;
    const size_t dense_headroom = (1152ULL << 20); // DFlash2 (408 MiB) + Scratch (56 MiB) + Prefill-1024 (218 MiB) + WDDM guard
    const bool use_tiered = (cfg_.tiered_kv == 1) ||
                            (cfg_.tiered_kv < 0 && cfg_.kv_qmode == 1 && cfg_.max_ctx >= 65536 &&
                             vfree_pre_kv < full_kv_tot + env_tot_est + dense_headroom);
    if (use_tiered) {
        cfg_.kv_qmode = 1;
        // v11 Phase 2B: Elastic 676-slot GPU Hot KV Pool (640 distant slots -> k_top_max=320, >20% coverage @ 102K!)
        // Auto-upgrades 548 -> 676 (+85 MiB) when max_ctx <= 262K and VRAM comfortably fits DFlash2 + Prefill-1024 + WDDM!
        if (cfg_.tiered_kv_slots == 548 && cfg_.max_ctx <= 262144 && vfree_pre_kv >= (1650ULL << 20)) {
            cfg_.tiered_kv_slots = TieredKvManager::kDistStart + 640; // 676 slots (448.9 MiB)
        }
        cfg_.tiered_kv_slots = std::max(TieredKvManager::kDistStart + 512, cfg_.tiered_kv_slots);
        if (cfg_.qsa_sparse_k <= 0) cfg_.qsa_sparse_k = 101;
        const int max_per_head_dist = std::max(1, (cfg_.tiered_kv_slots - TieredKvManager::kDistStart) / 2);
        cfg_.qsa_sparse_k   = std::min(cfg_.qsa_sparse_k, max_per_head_dist);
        cfg_.qsa_sparse_max = std::clamp(cfg_.qsa_sparse_max, cfg_.qsa_sparse_k, max_per_head_dist);
    } else if (cfg_.qsa_sparse_k < 0) {
        // Auto-enable 10-layer Quest Sparse (K_top=101, adapt=1, max=320) at >= 131K for 100% GPU-resident Crazy 262K/512K flatline!
        cfg_.qsa_sparse_k = (cfg_.max_ctx >= 131072 && cfg_.kv_qmode == 1) ? 101 : 0;
        if (cfg_.qsa_sparse_k > 0 && cfg_.qsa_sparse_max > 320) cfg_.qsa_sparse_max = 320;
    }

    const int kv_alloc_toks = use_tiered ? (cfg_.tiered_kv_slots * TieredKvManager::kBlockToks) : cfg_.max_ctx;
    const size_t kv_bytes = qsa_kv_total_bytes(kv_alloc_toks, QSA_NKV, QSA_HD, cfg_.kv_qmode);
    if (!use_tiered && cfg_.max_ctx >= 131072) {
        std::fprintf(stderr, "[qwen4-sm75] v11 Pillar 0: 100%% GPU-Resident %dK KV (%.2f GiB KV fits in %.2f GiB free VRAM -> 0 PCIe DMA!)\n",
                     cfg_.max_ctx / 1024, (2.0 * N_QSA * kv_bytes) / 1073741824.0, vfree_pre_kv / 1073741824.0);
    }
    for (int i = 0; i < N_QSA; ++i) {
        CK_RET(cudaMalloc(&d_qsa_k_[i], kv_bytes), "qsa_k");
        CK_RET(cudaMalloc(&d_qsa_v_[i], kv_bytes), "qsa_v");
    }
    CK_RET(cudaMalloc(&d_ptr_qsa_k_, N_QSA * sizeof(void*)), "ptr_qsa_k");
    CK_RET(cudaMalloc(&d_ptr_qsa_v_, N_QSA * sizeof(void*)), "ptr_qsa_v");
    CK_RET(cudaMemcpy(d_ptr_qsa_k_, d_qsa_k_, N_QSA * sizeof(void*), cudaMemcpyHostToDevice), "ptr_qsa_k H2D");
    CK_RET(cudaMemcpy(d_ptr_qsa_v_, d_qsa_v_, N_QSA * sizeof(void*), cudaMemcpyHostToDevice), "ptr_qsa_v H2D");
    if ((cfg_.qsa_sparse_k > 0 || cfg_.pf_sparse_k > 0 || use_tiered) && cfg_.kv_qmode == 1) {
        const size_t env_blks  = (size_t)((cfg_.max_ctx + 63) / 64);
        const size_t env_bytes = env_blks * QSA_NKV * QSA_ENV_BLK_BYTES; // v11 Dual-32t Sound-Bound INT8 (528 B/blk/kvh)
        for (int i = 0; i < N_QSA; ++i) {
            CK_RET(cudaMalloc(&d_qsa_kmin_[i], env_bytes), "qsa_kmin");
            CK_RET(cudaMalloc(&d_qsa_kmax_[i], env_bytes), "qsa_kmax");
        }
        CK_RET(cudaMalloc(&d_ptr_qsa_kmin_, N_QSA * sizeof(half*)), "ptr_qsa_kmin");
        CK_RET(cudaMalloc(&d_ptr_qsa_kmax_, N_QSA * sizeof(half*)), "ptr_qsa_kmax");
        CK_RET(cudaMemcpy(d_ptr_qsa_kmin_, d_qsa_kmin_, N_QSA * sizeof(half*), cudaMemcpyHostToDevice), "ptr_qsa_kmin H2D");
        CK_RET(cudaMemcpy(d_ptr_qsa_kmax_, d_qsa_kmax_, N_QSA * sizeof(half*), cudaMemcpyHostToDevice), "ptr_qsa_kmax H2D");
        CK_RET(cudaMalloc(&d_qsa_blk_list_,      (size_t)N_QSA * QSA_NKV * 512 * sizeof(int32_t)), "qsa_blk_list");
        CK_RET(cudaMalloc(&d_qsa_n_blks_,        (size_t)N_QSA * QSA_NKV * sizeof(int32_t)),       "qsa_n_blks");
        CK_RET(cudaMalloc(&d_qsa_sparse_page_,   (size_t)N_QSA * QSA_NKV * sizeof(int32_t)),       "qsa_sparse_page");
        CK_RET(cudaMalloc(&d_qsa_sparse_scores_, (size_t)QSA_NKV * 16384 * sizeof(float)),         "qsa_sparse_scores");
        std::fprintf(stderr, "[qwen4-sm75] v11 Dual-32t INT8 Quest Sparse QSA enabled: K_top=%d (adapt=%d max=%d, 2x spatial SNR) | K-envelope=%.1f MiB VRAM\n",
                     cfg_.qsa_sparse_k, (int)cfg_.qsa_sparse_adapt, cfg_.qsa_sparse_max, (2.0 * N_QSA * env_bytes) / 1048576.0);
    }
    if (use_tiered) {
        CK_RET(cudaMalloc(&d_qsa_slot_list_,   (size_t)N_QSA * QSA_NKV * 512 * sizeof(int32_t)), "qsa_slot_list");
        CK_RET(cudaMalloc(&d_qsa_slot_n_blks_, (size_t)N_QSA * QSA_NKV * sizeof(int32_t)),       "qsa_slot_n_blks");
        CK_RET(cudaHostAlloc(&h_pf_sp_blks_,   (size_t)QSA_NKV * 512 * sizeof(int32_t), cudaHostAllocDefault), "h_pf_sp_blks");
        CK_RET(cudaHostAlloc(&h_pf_sp_n_,      (size_t)QSA_NKV * sizeof(int32_t),       cudaHostAllocDefault), "h_pf_sp_n");
        const int pin_gb = std::clamp(cfg_.ram_budget_gb - 19, 2, 6);
        const size_t max_pin_bytes = (size_t)pin_gb << 30;
        const size_t pool_meta_off = qsa_kv_meta_off(kv_alloc_toks, QSA_NKV, QSA_HD, 1);
        if (!tiered_kv_.init(cfg_.max_ctx, cfg_.tiered_kv_slots, max_pin_bytes, d_qsa_k_, d_qsa_v_, pool_meta_off, err)) {
            return false;
        }
        std::fprintf(stderr,
                     "[qwen4-sm75] v10 Pillar 3A Tiered 1M KV Pool READY: max_ctx=%d | GPU pool=%d slots (%.1f MiB VRAM, 2 sink + 34 local + %d dist/2x256 prefill) | pf_sparse=%d | max_pinned=%d GiB\n",
                     cfg_.max_ctx, tiered_kv_.pool_blks(), (2.0 * N_QSA * kv_bytes) / 1048576.0,
                     tiered_kv_.dist_cap(), cfg_.pf_sparse_k, pin_gb);
    }
    CK_RET(cudaMalloc(&d_ple_hist_, (size_t)HD * 9 * 4), "ple_hist");

    // Compact scratch slab (single allocation!)
    auto layout_scratch = [&](AllocCursor& c) {
        d_x0_       = c.take<float>((size_t)MAX_T * D);
        d_ple_emb_  = c.take<float>((size_t)MAX_T * D);
        d_R_        = c.take<float>((size_t)MAX_T * HD);
        d_xn_       = c.take<float>((size_t)MAX_T * HD);
        d_down_inj_ = c.take<float>((size_t)MAX_T * 260);
        d_inj_      = c.take<float>((size_t)MAX_T * HC);
        d_hc_gate_  = c.take<float>((size_t)MAX_T * HD);
        d_mixed_    = c.take<float>((size_t)MAX_T * D);
        d_ple_kv_   = c.take<float>((size_t)MAX_T * (HD + D));
        d_ple_gated_= c.take<float>((size_t)MAX_T * HD);
        d_ple_normg_= c.take<float>((size_t)MAX_T * HD);
        d_gdn_ab_   = c.take<float>((size_t)MAX_T * 64);
        d_gdn_y_    = c.take<float>((size_t)MAX_T * 4096);
        d_gdn_ss_   = c.take<float>((size_t)GDN_HV * MAX_T * 8);
        d_gdn_pivot_= c.take<float>((size_t)4 * GDN_HV * GDN_S * GDN_S); // v10 Pillar 2C: 4-slot (8 MiB) shared mid-chain pivot scratch!
        d_hc_ss_part_ = c.take<float>((size_t)MAX_T * HC * (D >> 4));
        d_qsa_qkv_  = c.take<float>((size_t)MAX_T * 9216);
        d_qsa_qrot_ = c.take<float>((size_t)MAX_T * 4096);
        const int qsa_max_sp = std::max(136, sm_count);
        d_qsa_scr_  = c.take<float>((size_t)MAX_T * QSA_NH * qsa_max_sp * (QSA_HD + 2));
        d_qsa_out_  = c.take<float>((size_t)MAX_T * 4096);
        d_block_out_= c.take<float>((size_t)MAX_T * D);
        d_rlogits_  = c.take<float>((size_t)MAX_T * (N_EXP + 1));
        d_topk_ids_ = c.take<int32_t>((size_t)MAX_T * TOP_K);
        d_topk_w_   = c.take<float>((size_t)MAX_T * TOP_K);
        d_sh_gate_  = c.take<float>(MAX_T);
        d_sh_gu_    = c.take<float>((size_t)MAX_T * 2 * I_MOE);
        d_sh_y_     = c.take<float>((size_t)MAX_T * D);
        d_logits_   = nullptr; // fused away by sm75_matmul_argmax (saves 15.9 MiB VRAM!)
        d_split_    = c.take<float>((size_t)8 * MAX_T * HD);
        d_split_sh_ = c.take<float>((size_t)4 * MAX_T * D);
        d_pos0_     = c.take<int32_t>(4);
        d_draft_ids_= c.take<int32_t>(MAX_T);
        d_argmax_   = c.take<int32_t>(MAX_T);
        d_keep_        = c.take<int32_t>(1);
        d_next_tok_    = c.take<int32_t>(1);
        d_tree_parent_ = c.take<int32_t>(MAX_T);
        d_tree_depth_  = c.take<int32_t>(MAX_T);
        d_tree_mask_   = c.take<uint32_t>(MAX_T);
        d_win_path_    = c.take<int32_t>(MAX_T);
        d_taps_packed_ = c.take<float>((size_t)MAX_T * 5 * D);
        d_bar_state_ = c.take<int32_t>(64);
        d_arg_val_   = c.take<float>((size_t)MAX_T * 8192);
        d_arg_idx_   = c.take<int32_t>((size_t)MAX_T * 8192);

        auto alloc_qa = [&](QuantAct& qa, int maxK) {
            qa.max_T = MAX_T; qa.max_K = maxK;
            qa.q_dp = c.take<int8_t>((size_t)MAX_T * maxK);
            qa.q_tc = c.take<int32_t>((size_t)2 * (maxK / 16) * 32);
            qa.ds   = c.take<float2>((size_t)MAX_T * (maxK / 32));
        };
        alloc_qa(act_hd_, HD);
        alloc_qa(act_lr_, LR);
        alloc_qa(act_d_, D);
        alloc_qa(act_4096_, 4096);
        alloc_qa(act_512_, I_MOE);

        const int max_p = MAX_T * TOP_K;
        moe_plan_.n_unique  = c.take<int32_t>(1);
        moe_plan_.uniq_exp  = c.take<int32_t>(max_p);
        moe_plan_.grp_start = c.take<int32_t>(max_p + 1);
        moe_plan_.grp_count = c.take<int32_t>(max_p);
        moe_plan_.pair_tok  = c.take<int32_t>(max_p);
        moe_plan_.pair_slot = c.take<int32_t>(max_p);
        moe_plan_.gu_out    = c.take<float>((size_t)max_p * 2 * I_MOE);
        moe_plan_.dn_x_dp   = c.take<int8_t>((size_t)max_p * I_MOE);
        moe_plan_.dn_x_ds   = c.take<float2>((size_t)max_p * (I_MOE / 32));
        moe_plan_.dn_out    = c.take<float>((size_t)max_p * D);
    };
    AllocCursor c1;
    layout_scratch(c1);
    CK_RET(cudaMalloc(&d_scratch_slab_, c1.pos), "cudaMalloc scratch_slab");
    AllocCursor c2{0, d_scratch_slab_};
    layout_scratch(c2);

    // Pinned host staging buffers
    CK_RET(cudaHostAlloc(&h_x0_pin_,   (size_t)MAX_T * D * 4, cudaHostAllocDefault), "h_x0_pin");
    CK_RET(cudaHostAlloc(&h_ple_pin_,  (size_t)MAX_T * D * 4, cudaHostAllocDefault), "h_ple_pin");
    CK_RET(cudaHostAlloc(&h_meta_pin_, 128 * sizeof(int32_t), cudaHostAllocDefault), "h_meta_pin");

    if (cfg_.commit_mode == 1) {
        int lo_p = 0, hi_p = 0;
        cudaDeviceGetStreamPriorityRange(&lo_p, &hi_p);
        CK_RET(cudaStreamCreateWithPriority(&s_,    cudaStreamNonBlocking, hi_p), "stream_hi");
        CK_RET(cudaStreamCreateWithPriority(&s_sh_, cudaStreamNonBlocking, lo_p), "stream_lo");
    } else {
        CK_RET(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking), "stream");
        CK_RET(cudaStreamCreateWithFlags(&s_sh_, cudaStreamNonBlocking), "stream_sh");
    }
    CK_RET(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming), "ev_fork");
    CK_RET(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming), "ev_join");

    reset();

    // Join concurrent PLE RAM load thread before returning READY!
    if (ple_thr.joinable()) ple_thr.join();
    if (!ple_ok) { err = ple_err; return false; }

    size_t vfree1 = 0, vtot1 = 0;
    cudaMemGetInfo(&vfree1, &vtot1);
    const double alloc_gib = (vfree0 > vfree1) ? ((double)(vfree0 - vfree1) / 1073741824.0) : 0.0;
    double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    if (cfg_.vram_cap_gb > 0.0f) {
        std::fprintf(stderr, "[qwen4-sm75] Engine READY in %.2f s | scratch=%.1f MiB | VRAM alloc=%.2f GiB / cap=%.1f GiB (virt_free=%.2f GiB, real_free=%.2f GiB)\n",
                     tot_s, c1.pos / 1048576.0, alloc_gib, cfg_.vram_cap_gb,
                     effective_vram_free() / 1073741824.0, vfree1 / 1073741824.0);
    } else {
        std::fprintf(stderr, "[qwen4-sm75] Engine READY in %.2f s | scratch=%.1f MiB | VRAM free=%.2f GiB / %.2f GiB\n",
                     tot_s, c1.pos / 1048576.0, vfree1 / 1073741824.0, vtot1 / 1073741824.0);
    }
    return true;
}

void Qwen4Sm75Engine::reset() {
    flush_pending_commit();
    pos_ = 0;
    ple_ctx_[0] = -1;
    ple_ctx_[1] = -1;
    const size_t gdn_state_bytes = (size_t)GDN_S * GDN_HV * GDN_S * (cfg_.gdn_fp16 ? sizeof(half) : sizeof(float));
    for (int i = 0; i < N_GDN; ++i) {
        cudaMemsetAsync(d_gdn_states_[i], 0, gdn_state_bytes, s_);
        cudaMemsetAsync(d_gdn_convs_[i],  0, (size_t)HD * 3 * 4, s_);
    }
    cudaMemsetAsync(d_ple_hist_, 0, (size_t)HD * 9 * 4, s_);
    cudaMemsetAsync(d_bar_state_, 0, 64 * sizeof(int32_t), s_);
    if (d_qsa_sparse_page_) {
        cudaMemsetAsync(d_qsa_sparse_page_, 0xFF, (size_t)N_QSA * QSA_NKV * sizeof(int32_t), s_);
    }
    if (d_qsa_n_blks_) {
        cudaMemsetAsync(d_qsa_n_blks_, 0xFF, (size_t)N_QSA * QSA_NKV * sizeof(int32_t), s_);
    }
    if (tiered_kv_.is_ready()) {
        tiered_kv_.reset_sequence();
        tiered_last_page_   = -1;
        tiered_flushed_blk_ = 0;
        if (d_qsa_slot_n_blks_) {
            cudaMemsetAsync(d_qsa_slot_n_blks_, 0xFF, (size_t)N_QSA * QSA_NKV * sizeof(int32_t), s_);
        }
    }
    cudaStreamSynchronize(s_);
}

void Qwen4Sm75Engine::record_forward(int T, bool commit_state, bool compute_logits, bool spec_accept, cudaStream_t st, uint32_t skip_mask, bool allow_sparse, bool tiered_resolve, bool warm_lru, int seg_idx, StageEvTimer* stimer, int stop_layer, int stop_stage) {
    // skip_mask bits (ONLY used by graph ablation profiler; 0 in all normal runs!):
    //  bit 0: skip HC, bit 1: skip GDN proj, bit 2: skip GDN rec, bit 3: skip QSA,
    //  bit 4: skip Router, bit 5: skip SharedExp, bit 6: skip MoE GU/Sw/DN, bit 7: skip Combine, bit 8: skip LMHead
    auto st_b = [&](int sid) -> int { return stimer ? stimer->begin(sid, st) : -1; };
    auto st_e = [&](int id) { if (stimer && id >= 0) stimer->end(id, st); };
    const bool seg_mode = (seg_idx >= 0);
    const int  l_begin  = (seg_idx <= 0) ? 0 : ((seg_idx - 1) * 4 + 3);
    bool hc_norm_done = false;
    bool hc_ss_ready  = false;
    if (seg_idx <= 0) {
        if (!(skip_mask & 1u)) {
            op_embed_broadcast_norm_quant(d_x0_, d_R_, layers_[0].hc_attn.d_norm, d_xn_, act_hd_, T, D, EPS, st);
            hc_norm_done = true;
        } else {
            op_embed_broadcast(d_x0_, d_R_, T, D, st);
        }
    }

    static constexpr int kTapLayers[5] = {20, 24, 28, 32, 36}; // block-input = target_layer_ids + 1 (post-QSA!)
    int tap_ptr = 0;
    while (tap_ptr < 5 && kTapLayers[tap_ptr] < l_begin) ++tap_ptr;
    const bool use_tree = spec_accept;
    const int32_t*  tp = use_tree ? d_tree_parent_ : nullptr;
    const int32_t*  td = use_tree ? d_tree_depth_  : nullptr;
    const uint32_t* tm = use_tree ? d_tree_mask_   : nullptr;
    int32_t*        wp = use_tree ? d_win_path_    : nullptr;

    const bool use_mega_hc_v2 = can_mega_hc_v2_ && ((skip_mask & (1u | 512u | 1024u | 2048u | 4096u)) == 0u) &&
                                ((cfg_.coop_hc_mode == 4 && T <= 8) ||
                                 (cfg_.coop_hc_mode == 5 && T <= 3));
    const bool use_mega_hc = use_mega_hc_v2 || (can_mega_hc_ && ((skip_mask & (1u | 512u | 1024u | 2048u | 4096u)) == 0u) &&
                             ((cfg_.coop_hc_mode == 2) ||
                              (cfg_.coop_hc_mode == 1 && T <= 3) ||
                              (cfg_.coop_hc_mode == 3 && T >= 4)));

    auto run_hc_read = [&](const HcLayerWeights& hc, bool has_inj, bool quant_mixed, cudaStream_t cs, bool fwht_d = false) {
        if (skip_mask & 1u) { hc_norm_done = false; hc_ss_ready = false; return; }
        int _ti = st_b(1);
        if (use_mega_hc) {
            const float* d_R_opt  = hc_norm_done ? nullptr : d_R_;
            const float* d_ss_opt = (!hc_norm_done && hc_ss_ready) ? d_hc_ss_part_ : nullptr;
            const float* d_wn_opt = hc_norm_done ? nullptr : hc.d_norm;
            bool ok = false;
            if (use_mega_hc_v2) {
                ok = hc_mega_v2_sm75(hc.down_inj, hc.up, d_R_opt, d_ss_opt, d_wn_opt, EPS,
                                     d_xn_, act_hd_, has_inj ? d_inj_ : nullptr, d_mixed_,
                                     quant_mixed ? &act_d_ : nullptr, d_split_, d_bar_state_ + 10, T, D, cs, fwht_d);
            } else {
                ok = hc_mega_sm75(hc.down_inj, hc.up, d_R_opt, d_ss_opt, d_wn_opt, EPS,
                                  d_xn_, act_hd_, has_inj ? d_inj_ : nullptr, d_mixed_,
                                  quant_mixed ? &act_d_ : nullptr, d_split_, d_bar_state_ + 10, T, D, cs, fwht_d);
            }
            if (ok) {
                hc_norm_done = false;
                hc_ss_ready  = false;
                st_e(_ti);
                return;
            }
        }
        if (!hc_norm_done && !(skip_mask & 512u)) {
            if (hc_ss_ready) op_hc_norm_quant_hiocc(d_R_, d_hc_ss_part_, hc.d_norm, d_xn_, act_hd_, T, D, EPS, cs);
            else             op_hc_norm_quant(d_R_, hc.d_norm, d_xn_, act_hd_, T, D, EPS, cs);
        }
        hc_norm_done = false;
        hc_ss_ready  = false;
        if (!(skip_mask & 1024u)) {
            hc_down_silu_quant_v4_sm75(hc.down_inj, act_hd_, has_inj ? d_inj_ : nullptr, act_lr_,
                                       d_split_, d_bar_state_, T, cs);
        }
        if (!(skip_mask & 2048u)) {
            hc_up_mix_quant_sm75(hc.up, act_lr_, d_xn_, d_mixed_, quant_mixed ? &act_d_ : nullptr, T, D, HC, cs, fwht_d);
        }
        st_e(_ti);
    };

    for (int l = l_begin; l < L; ++l) {
        const LayerWeights& lw = layers_[l];
        const bool resume_qsa = (seg_idx > 0 && l == l_begin);

        if (!resume_qsa) {
            if (l == 1 && !cfg_.ple_gguf.empty()) {
                int _tp = st_b(0);
                sm75_matmul(ple_w_.kv_proj, act_d_, d_ple_emb_, d_ple_kv_, T, d_split_, st);
                op_ple_postops(d_ple_kv_, d_R_, ple_w_.d_norm_key, ple_w_.d_norm_query, ple_w_.d_norm_conv,
                               ple_w_.d_conv_w, d_ple_hist_, d_ple_gated_, d_ple_normg_,
                               T, D, HC, EPS, commit_state, st, tp, td);
                st_e(_tp);
                hc_norm_done = false;
                hc_ss_ready  = false;
            }

            run_hc_read(lw.hc_attn, true, true, st);
            if (stop_layer == l && stop_stage == 1) return;

            if (tap_ptr < 5 && l == kTapLayers[tap_ptr]) {
                cudaMemcpy2DAsync(d_taps_packed_ + (size_t)tap_ptr * D, (size_t)(5 * D) * 4,
                                  d_mixed_, (size_t)D * 4, (size_t)D * 4, (size_t)T,
                                  cudaMemcpyDeviceToDevice, st);
                ++tap_ptr;
            }
        }

        int out_sk = 1;
        if (!lw.is_qsa) {
            int gi = lw.gdn_idx;
            float* qkvz_buf = d_gdn_qkvz_sav_[gi];
            float* qkv_buf  = d_gdn_qkv_sav_[gi];
            float* gate_buf = d_gdn_gate_sav_[gi];
            float* beta_buf = d_gdn_beta_sav_[gi];
            if (!(skip_mask & 2u)) {
                int _t = st_b(2);
                sm75_matmul(lw.gdn_qkvz, act_d_, nullptr, qkvz_buf, T, d_split_, st);
                st_e(_t);
            }
            if (!(skip_mask & 4u)) {
                int _t = st_b(3);
                op_gdn_preprocess(qkvz_buf, (const half*)lw.gdn_ab.d_qs, d_mixed_, lw.d_conv_w, lw.d_dt_bias, lw.d_ssm_a,
                                  d_gdn_convs_[gi], qkv_buf, gate_buf, beta_buf,
                                  T, D, GDN_HK, GDN_HV, GDN_S, EPS, commit_state, st, tp);
                st_e(_t);
                int _t2 = st_b(4);
                op_gdn_step_norm_quant(d_gdn_states_[gi], qkv_buf, qkvz_buf, gate_buf, beta_buf,
                                       lw.d_ssm_norm, d_gdn_y_, act_4096_,
                                       d_gdn_ss_, d_bar_state_ + 16,
                                       T, GDN_HK, GDN_HV, GDN_S, EPS, commit_state, st, cfg_.gdn_fp16,
                                       /*commit_root=*/use_tree, tp, use_tree ? d_gdn_pivot_ : nullptr);
                st_e(_t2);
            }
            if (!(skip_mask & 2u)) {
                if (!(skip_mask & 1u)) {
                    int _t = st_b(2);
                    sm75_out_proj_hc_inject(lw.gdn_out, act_4096_, d_inj_, d_R_, d_hc_ss_part_, T, st);
                    st_e(_t);
                    if (use_mega_hc) {
                        hc_norm_done = false;
                        hc_ss_ready  = true;
                    } else {
                        if (!(skip_mask & 4096u)) {
                            int _tn = st_b(1);
                            op_hc_norm_quant_hiocc(d_R_, d_hc_ss_part_, lw.hc_ffn.d_norm, d_xn_, act_hd_, T, D, EPS, st);
                            st_e(_tn);
                        }
                        hc_norm_done = true;
                        hc_ss_ready  = false;
                    }
                } else {
                    out_sk = sm75_matmul_splitk(lw.gdn_out, act_4096_, nullptr, d_block_out_, T, d_split_, st);
                    op_hc_inject(d_R_, (out_sk > 1) ? d_split_ : d_block_out_, d_inj_, T, D, HC, out_sk, st);
                }
            }
        } else if (!(skip_mask & 8u)) {
            int qi = lw.qsa_idx;
            const int kv_cap = kv_cap_toks();
            const int tring  = tiered_ring();
            if (!resume_qsa) {
                int _tq = st_b(5);
                sm75_matmul(lw.qsa_qkv, act_d_, nullptr, d_qsa_qkv_, T, d_split_, st);
                if (tiered_kv_.is_ready() && !allow_sparse) {
                    tiered_kv_.wait_flush_done_on_compute(st);
                }
                op_qsa_norm_rope_kv_append(d_qsa_qkv_, lw.d_q_norm, lw.d_k_norm, d_qsa_qrot_,
                                           d_qsa_k_[qi], d_qsa_v_[qi], d_pos0_, T, kv_cap,
                                           QSA_NH, QSA_NKV, QSA_HD, QSA_ROT, ROPE_THETA, EPS, st, td, cfg_.kv_qmode, tring);
                st_e(_tq);
            }
            if (tiered_kv_.is_ready() && !allow_sparse) {
                run_qsa_prefill_tiered(qi, pos_, T, d_qsa_qrot_, d_qsa_qkv_, d_pos0_,
                                       d_qsa_scr_, d_qsa_out_, act_4096_, st, warm_lru);
            } else {
                const int32_t* bl_ptr = nullptr;
                const int32_t* nb_ptr = nullptr;
                if (tiered_kv_.is_ready()) {
                    int32_t* sl_qi = d_qsa_slot_list_   + (size_t)qi * QSA_NKV * 512;
                    int32_t* sn_qi = d_qsa_slot_n_blks_ + (size_t)qi * QSA_NKV;
                    if (!resume_qsa && (seg_mode || tiered_resolve)) {
                        int32_t* bl_qi = d_qsa_blk_list_    + (size_t)qi * QSA_NKV * 512;
                        int32_t* nb_qi = d_qsa_n_blks_      + (size_t)qi * QSA_NKV;
                        int32_t* pg_qi = d_qsa_sparse_page_ + (size_t)qi * QSA_NKV;
                        op_qsa_sparse_select(d_qsa_qrot_, d_qsa_kmin_[qi], d_qsa_kmax_[qi], d_pos0_,
                                             pg_qi, d_qsa_sparse_scores_, bl_qi, nb_qi, cfg_.qsa_sparse_k, QSA_NH, QSA_NKV, QSA_HD, st,
                                             cfg_.qsa_sparse_max, cfg_.qsa_sparse_adapt, cfg_.max_ctx);
                        // v11 Pillar 2C: GPU L2 80KB Hit Fast-Path (CUDA-Graph safe via d_pos0_!)
                        op_tiered_try_resolve(d_pos0_, tiered_kv_.max_blks(), tiered_kv_.d_slot_of_blk(qi),
                                              bl_qi, nb_qi, sl_qi, sn_qi, tiered_kv_.d_miss_cnt(), st);
                        cudaMemcpyAsync(tiered_kv_.h_miss_cnt(), tiered_kv_.d_miss_cnt(), 4, cudaMemcpyDeviceToHost, st);
                        if (seg_mode) return; // End CUDA Graph segment `qi` right before host miss check!
                        tiered_kv_.finish_gpu_try_resolve(qi, pos_, bl_qi, nb_qi, sl_qi, sn_qi, st);
                    }
                    bl_ptr = sl_qi;
                    nb_ptr = sn_qi;
                } else if (allow_sparse && d_qsa_blk_list_ != nullptr) {
                    int32_t* bl_qi = d_qsa_blk_list_ + (size_t)qi * QSA_NKV * 512;
                    int32_t* nb_qi = d_qsa_n_blks_   + (size_t)qi * QSA_NKV;
                    int32_t* pg_qi = d_qsa_sparse_page_ + (size_t)qi * QSA_NKV;
                    op_qsa_sparse_select(d_qsa_qrot_, d_qsa_kmin_[qi], d_qsa_kmax_[qi], d_pos0_,
                                         pg_qi, d_qsa_sparse_scores_, bl_qi, nb_qi, cfg_.qsa_sparse_k, QSA_NH, QSA_NKV, QSA_HD, st,
                                         cfg_.qsa_sparse_max, cfg_.qsa_sparse_adapt, cfg_.max_ctx);
                    bl_ptr = bl_qi;
                    nb_ptr = nb_qi;
                }
                int _ta = st_b(6);
                op_qsa_attn_gate_quant(d_qsa_qrot_, d_qsa_qkv_, d_qsa_k_[qi], d_qsa_v_[qi], d_pos0_,
                                       T, kv_cap, QSA_NH, QSA_NKV, QSA_HD,
                                       d_qsa_scr_, d_qsa_out_, act_4096_, st, td, tm, cfg_.kv_qmode, bl_ptr, nb_ptr, tring);
                st_e(_ta);
            }
            if (!(skip_mask & 1u)) {
                int _to = st_b(5);
                sm75_out_proj_hc_inject(lw.qsa_out, act_4096_, d_inj_, d_R_, d_hc_ss_part_, T, st);
                st_e(_to);
                if (use_mega_hc) {
                    hc_norm_done = false;
                    hc_ss_ready  = true;
                } else {
                    if (!(skip_mask & 4096u)) {
                        int _tn = st_b(1);
                        op_hc_norm_quant_hiocc(d_R_, d_hc_ss_part_, lw.hc_ffn.d_norm, d_xn_, act_hd_, T, D, EPS, st);
                        st_e(_tn);
                    }
                    hc_norm_done = true;
                    hc_ss_ready  = false;
                }
            } else {
                out_sk = sm75_matmul_splitk(lw.qsa_out, act_4096_, nullptr, d_block_out_, T, d_split_, st);
                op_hc_inject(d_R_, (out_sk > 1) ? d_split_ : d_block_out_, d_inj_, T, D, HC, out_sk, st);
            }
        }

        if (stop_layer == l && stop_stage == 2) return;
        const int active_k = cfg_.layer_topk(l);
        const bool run_sh  = !(skip_mask & 32u);
        const bool run_moe = !(skip_mask & 64u);
        const bool fuse_cpu_t1_kick = (T == 1 && run_moe && cpu_moe_.ready() && !imat_cal_active_ && !(skip_mask & 16u));
        bool did_fused_router = false;
        if (((T == 1) || (use_mega_hc_v2 && T >= 4 && T <= 8)) && use_mega_hc && !(skip_mask & (1u | 16u)) && !imat_cal_active_) {
            const float* d_R_opt  = hc_norm_done ? nullptr : d_R_;
            const float* d_ss_opt = (!hc_norm_done && hc_ss_ready) ? d_hc_ss_part_ : nullptr;
            const float* d_wn_opt = hc_norm_done ? nullptr : lw.hc_ffn.d_norm;
            int _thr = st_b(1);
            bool ok = false;
            if (use_mega_hc_v2) {
                ok = hc_mega_v2_sm75(lw.hc_ffn.down_inj, lw.hc_ffn.up, d_R_opt, d_ss_opt, d_wn_opt, EPS,
                                     d_xn_, act_hd_, d_inj_, d_mixed_, &act_d_, d_split_, d_bar_state_ + 10,
                                     T, D, st, lw.fwht_gu,
                                     &lw.router_sh, d_rlogits_, d_topk_ids_, d_topk_w_, d_sh_gate_,
                                     (T >= 4) ? &moe_plan_ : nullptr,
                                     N_EXP, active_k, cfg_.moe_drop_w,
                                     fuse_cpu_t1_kick ? (d_exp_is_cold_ + (size_t)l * N_EXP) : nullptr,
                                     fuse_cpu_t1_kick ? d_cpu_mb_ : nullptr,
                                     fuse_cpu_t1_kick ? d_cpu_sync_ : nullptr, l);
            } else if (T == 1) {
                ok = hc_mega_sm75(lw.hc_ffn.down_inj, lw.hc_ffn.up, d_R_opt, d_ss_opt, d_wn_opt, EPS,
                                  d_xn_, act_hd_, d_inj_, d_mixed_, &act_d_, d_split_, d_bar_state_ + 10,
                                  1, D, st, lw.fwht_gu,
                                  &lw.router_sh, d_rlogits_, d_topk_ids_, d_topk_w_, d_sh_gate_,
                                  N_EXP, active_k, cfg_.moe_drop_w,
                                  fuse_cpu_t1_kick ? (d_exp_is_cold_ + (size_t)l * N_EXP) : nullptr,
                                  fuse_cpu_t1_kick ? d_cpu_mb_ : nullptr,
                                  fuse_cpu_t1_kick ? d_cpu_sync_ : nullptr, l);
            }
            if (ok) {
                hc_norm_done = false;
                hc_ss_ready  = false;
                did_fused_router = true;
            }
            st_e(_thr);
        }
        if (!did_fused_router) {
            run_hc_read(lw.hc_ffn, true, true, st, lw.fwht_gu);
            if (!(skip_mask & 16u)) {
                int _tr = st_b(7);
                router_topk_fused_sm75(lw.router_sh, d_mixed_, d_rlogits_, d_topk_ids_, d_topk_w_, d_sh_gate_,
                                       moe_plan_, d_bar_state_ + 9, T, N_EXP, active_k, st, cfg_.moe_drop_w,
                                       fuse_cpu_t1_kick ? (d_exp_is_cold_ + (size_t)l * N_EXP) : nullptr,
                                       fuse_cpu_t1_kick ? &act_d_ : nullptr,
                                       fuse_cpu_t1_kick ? d_cpu_mb_ : nullptr,
                                       fuse_cpu_t1_kick ? d_cpu_sync_ : nullptr,
                                       l, D, d_split_);
                st_e(_tr);
            }
        }
        if (stop_layer == l && stop_stage == 3) return;
        if (imat_cal_active_) {
            op_imat_accum_gu(d_mixed_, d_cal_h_gu_ + (size_t)l * D, T, D, st);
        }

        // Unified Single-Stream Fused SharedExp + MoE (DELETES ALL 120 SharedExp Graph Nodes & ZERO fork/join stalls!)
        int sh_dn_sk = 1;
        const Sm75Matrix* sh_gu_ptr = (run_sh && run_moe) ? &lw.shexp_gu : nullptr;
        const Sm75Matrix* sh_dn_ptr = (run_sh && run_moe) ? &lw.shexp_dn : nullptr;
        if (run_sh && !run_moe) {
            // Only used by profile_forward when skip_mask skips MoE but keeps SharedExp!
            shexp_gu_swiglu_quant_sm75(lw.shexp_gu, act_d_, act_512_, T, I_MOE, st);
            sh_dn_sk = sm75_matmul_splitk(lw.shexp_dn, act_512_, nullptr, d_sh_y_, T, d_split_sh_, st);
        }

        if (T == 1) {
            bool did_fused_combine = false;
            if (run_moe) {
                if (cpu_moe_.ready() && !fuse_cpu_t1_kick) {
                    moe_cpu_kick_t1(d_topk_ids_, d_exp_is_cold_ + (size_t)l * N_EXP, act_d_,
                                    d_cpu_mb_, d_cpu_sync_, l, active_k, D, st);
                }
                int _tgu = st_b(8);
                moe_t1_gu_swiglu_quant_iq4xs(lw.d_exp_gu_slab, lw.exp_gu_stride, act_d_, d_topk_ids_,
                                             moe_plan_.dn_x_dp, moe_plan_.dn_x_ds, active_k, I_MOE, D, st,
                                             sh_gu_ptr, act_512_.q_dp, act_512_.ds, lw.exp_gu_fmt,
                                             lw.d_exp_gu_off, lw.d_exp_gu_fmt, lw.fwht_dn);
                st_e(_tgu);
                if (imat_cal_active_) {
                    op_imat_accum_dn_router(moe_plan_.dn_x_dp, moe_plan_.dn_x_ds, d_topk_ids_, d_topk_w_,
                                            d_cal_h_dn_ + (size_t)l * I_MOE,
                                            d_cal_exp_freq_ + (size_t)l * N_EXP,
                                            d_cal_exp_wsum_ + (size_t)l * N_EXP, T, active_k, I_MOE, st);
                }
                if (!(skip_mask & 128u)) {
                    int _tdn = st_b(9);
                    moe_t1_dn_combine_inject_q4k(lw.d_exp_dn_slab, lw.exp_dn_stride,
                                                 moe_plan_.dn_x_dp, moe_plan_.dn_x_ds,
                                                 d_topk_ids_, d_topk_w_,
                                                 nullptr, 1,
                                                 d_sh_gate_, d_inj_, d_R_,
                                                 active_k, I_MOE, D, st,
                                                 sh_dn_ptr, act_512_.q_dp, act_512_.ds,
                                                 d_hc_ss_part_, lw.exp_dn_fmt,
                                                 lw.d_exp_dn_off, lw.d_exp_dn_fmt,
                                                 cpu_moe_.ready() ? d_cpu_sync_ : nullptr,
                                                 cpu_moe_.ready() ? d_cpu_mb_ : nullptr);
                    st_e(_tdn);
                    did_fused_combine = true;
                    hc_norm_done = false;
                    hc_ss_ready  = true;
                } else {
                    moe_t1_dn_q4k(lw.d_exp_dn_slab, lw.exp_dn_stride, moe_plan_.dn_x_dp, moe_plan_.dn_x_ds,
                                  d_topk_ids_, moe_plan_.dn_out, active_k, I_MOE, D, st, lw.exp_dn_fmt,
                                  lw.d_exp_dn_off, lw.d_exp_dn_fmt);
                    if (cpu_moe_.ready()) {
                        moe_cpu_wait_scatter(moe_plan_, d_cpu_mb_, d_cpu_sync_, active_k, D, st);
                    }
                }
            }
            if (!did_fused_combine && !(skip_mask & 128u)) {
                int _tcb = st_b(10);
                op_moe_combine_inject(d_R_, moe_plan_.dn_out, d_topk_w_,
                                      (sh_dn_sk > 1) ? d_split_sh_ : d_sh_y_, d_sh_gate_, d_inj_,
                                      T, D, HC, active_k, sh_dn_sk, st, d_hc_ss_part_);
                st_e(_tcb);
                hc_norm_done = false;
                hc_ss_ready  = true;
            }
        } else {
            if (run_moe) {
                if (cpu_moe_.ready()) {
                    moe_cpu_kick_grouped(moe_plan_, d_exp_is_cold_ + (size_t)l * N_EXP, act_d_,
                                         d_cpu_mb_, d_cpu_sync_, l, T, D, st);
                }
                const int max_groups = std::min(T * active_k, N_EXP);
                int _tgu = st_b(8);
                moe_grouped_gu_swiglu_quant_iq4xs(lw.d_exp_gu_slab, lw.exp_gu_stride, act_d_, moe_plan_, T, max_groups, I_MOE, D, st,
                                                  sh_gu_ptr, act_512_.q_dp, act_512_.ds, lw.exp_gu_fmt,
                                                  lw.d_exp_gu_off, lw.d_exp_gu_fmt, lw.fwht_dn);
                st_e(_tgu);
                if (imat_cal_active_) {
                    op_imat_accum_dn_router(moe_plan_.dn_x_dp, moe_plan_.dn_x_ds, d_topk_ids_, d_topk_w_,
                                            d_cal_h_dn_ + (size_t)l * I_MOE,
                                            d_cal_exp_freq_ + (size_t)l * N_EXP,
                                            d_cal_exp_wsum_ + (size_t)l * N_EXP, T, active_k, I_MOE, st);
                }
                int _tdn = st_b(9);
                moe_grouped_dn_q4k(lw.d_exp_dn_slab, lw.exp_dn_stride, moe_plan_, T, max_groups, I_MOE, D, st, active_k,
                                   sh_dn_ptr, act_512_.q_dp, act_512_.ds, d_sh_y_, lw.exp_dn_fmt,
                                   lw.d_exp_dn_off, lw.d_exp_dn_fmt);
                st_e(_tdn);
                if (cpu_moe_.ready()) {
                    moe_cpu_wait_scatter(moe_plan_, d_cpu_mb_, d_cpu_sync_, active_k, D, st);
                }
            }
            if (!(skip_mask & 128u)) {
                int _tcb = st_b(10);
                op_moe_combine_inject(d_R_, moe_plan_.dn_out, d_topk_w_,
                                      (sh_dn_sk > 1) ? d_split_sh_ : d_sh_y_, d_sh_gate_, d_inj_,
                                      T, D, HC, active_k, sh_dn_sk, st, d_hc_ss_part_);
                hc_norm_done = false;
                hc_ss_ready  = true;
                st_e(_tcb);
            }
        }
        if (stop_layer == l) return;
    }

    if (commit_state && T == 1 && d_ptr_qsa_kmin_ != nullptr && (!tiered_kv_.is_ready() || allow_sparse)) {
        op_qsa_update_k_envelope_decode(d_ptr_qsa_k_, d_ptr_qsa_kmin_, d_ptr_qsa_kmax_,
                                        d_pos0_, nullptr, N_QSA, kv_cap_toks(), QSA_NKV, QSA_HD, cfg_.kv_qmode, st, tiered_ring());
    }

    if (compute_logits) {
        run_hc_read(out_hc_, false, true, st);
        if (!(skip_mask & 256u)) {
            int _tlm = st_b(11);
            sm75_matmul_argmax(lm_head_, act_d_, d_arg_val_, d_arg_idx_, d_argmax_,
                               d_draft_ids_, d_keep_, d_next_tok_, T, spec_accept, st, cfg_.core_lm_head, tp, wp);
            if (use_tree) {
                // Compact winning branch taps BEFORE ev_fork_ so next round's DFlash2 reads exact winning taps on s_!
                op_taps_compact(d_taps_packed_, d_keep_, d_win_path_, 5 * D, st);
            }
            st_e(_tlm);
        }
    }
}

void Qwen4Sm75Engine::record_commit(cudaStream_t st) {
    op_gdn_commit_all(d_ptr_conv_hists_, d_ptr_qkvz_sav_, d_ptr_states_,
                      d_ptr_qkv_sav_, d_ptr_gate_sav_, d_ptr_beta_sav_,
                      d_keep_, N_GDN, GDN_HK, GDN_HV, GDN_S, st, cfg_.gdn_fp16,
                      d_win_path_, /*root_already_committed=*/true);
    op_qsa_commit_kv_all(d_ptr_qsa_k_, d_ptr_qsa_v_, d_pos0_, d_keep_, d_win_path_,
                         N_QSA, kv_cap_toks(), QSA_NKV, QSA_HD, st, cfg_.kv_qmode, tiered_ring());
    if (d_ptr_qsa_kmin_ != nullptr) {
        op_qsa_update_k_envelope_decode(d_ptr_qsa_k_, d_ptr_qsa_kmin_, d_ptr_qsa_kmax_,
                                        d_pos0_, d_keep_, N_QSA, kv_cap_toks(), QSA_NKV, QSA_HD, cfg_.kv_qmode, st, tiered_ring());
    }
    if (!cfg_.ple_gguf.empty()) {
        op_ple_hist_commit(d_ple_hist_, d_ple_normg_, d_keep_, HD, st, d_win_path_);
    }
}

bool Qwen4Sm75Engine::ensure_graph_t1(std::string& err) {
    if (graph_t1_) return true;
    CK_RET(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal), "begin capture T=1");
    record_forward(1, true, true, false, s_);
    cudaGraph_t g = nullptr;
    CK_RET(cudaStreamEndCapture(s_, &g), "end capture T=1");
    size_t nnodes = 0;
    cudaGraphGetNodes(g, nullptr, &nnodes);
    CK_RET(cudaGraphInstantiate(&graph_t1_, g, 0), "instantiate T=1");
    cudaGraphDestroy(g);
    CK_RET(cudaGraphUpload(graph_t1_, s_), "upload T=1");
    CK_RET(cudaStreamSynchronize(s_), "sync T=1 upload");
    std::fprintf(stderr, "[qwen4-sm75] Captured T=1 CUDA Graph (%zu nodes — vs Strata's 1,644!)\n", nnodes);
    return true;
}

bool Qwen4Sm75Engine::ensure_graph_t1_seg(std::string& err) {
    if (graph_t1_seg_ready_) return true;
    if (graph_t1_seg_tried_) return false;
    graph_t1_seg_tried_ = true;
    size_t vf0 = 0, vt0 = 0;
    cudaMemGetInfo(&vf0, &vt0);
    if (vf0 < (224ULL << 20)) {
        std::fprintf(stderr, "[qwen4-sm75] Skipping 11-seg T=1 Tiered Graphs (only %.0f MiB free)\n", vf0 / 1048576.0);
        return false;
    }
    size_t tot_nodes = 0;
    for (int seg = 0; seg <= N_QSA; ++seg) {
        CK_RET(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal), "begin capture T=1 seg");
        record_forward(1, true, true, false, s_, 0, true, true, false, seg);
        cudaGraph_t g = nullptr;
        CK_RET(cudaStreamEndCapture(s_, &g), "end capture T=1 seg");
        size_t nn = 0;
        cudaGraphGetNodes(g, nullptr, &nn);
        tot_nodes += nn;
        CK_RET(cudaGraphInstantiate(&graph_t1_seg_[seg], g, 0), "instantiate T=1 seg");
        cudaGraphDestroy(g);
        CK_RET(cudaGraphUpload(graph_t1_seg_[seg], s_), "upload T=1 seg");
    }
    CK_RET(cudaStreamSynchronize(s_), "sync T=1 seg upload");
    size_t vf1 = 0, vt1 = 0;
    cudaMemGetInfo(&vf1, &vt1);
    graph_t1_seg_ready_ = true;
    std::fprintf(stderr, "[qwen4-sm75] Captured v11 11-Segment T=1 Tiered Page-Boundary Graphs (%zu nodes | VRAM: %.0f -> %.0f MiB)\n",
                 tot_nodes, vf0 / 1048576.0, vf1 / 1048576.0);
    return true;
}

bool Qwen4Sm75Engine::ensure_graph_ver_seg(int T, std::string& err) {
    if (T < 2 || T > MAX_T) return false;
    if (graph_ver_seg_ready_[T]) return true;
    if (graph_ver_seg_tried_[T]) return false;
    graph_ver_seg_tried_[T] = true;
    size_t vf0 = 0, vt0 = 0;
    cudaMemGetInfo(&vf0, &vt0);
    const size_t min_free = (T >= 12)
        ? (d_pf_slab_ ? (160ULL << 20) : (320ULL << 20))
        : (d_pf_slab_ ? (96ULL << 20)  : (180ULL << 20));
    if (vf0 < min_free) {
        std::fprintf(stderr, "[qwen4-sm75] Skipping 11-seg T=%d Tiered Verify Graphs (only %.0f MiB free)\n", T, vf0 / 1048576.0);
        return false;
    }
    size_t tot_nodes = 0;
    for (int seg = 0; seg <= N_QSA; ++seg) {
        CK_RET(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal), "begin capture ver seg");
        record_forward(T, false, true, true, s_, 0, true, true, false, seg);
        cudaGraph_t g = nullptr;
        CK_RET(cudaStreamEndCapture(s_, &g), "end capture ver seg");
        size_t nn = 0;
        cudaGraphGetNodes(g, nullptr, &nn);
        tot_nodes += nn;
        CK_RET(cudaGraphInstantiate(&graph_ver_seg_[T][seg], g, 0), "instantiate ver seg");
        cudaGraphDestroy(g);
        CK_RET(cudaGraphUpload(graph_ver_seg_[T][seg], s_), "upload ver seg");
    }
    CK_RET(cudaStreamSynchronize(s_), "sync ver seg upload");
    size_t vf1 = 0, vt1 = 0;
    cudaMemGetInfo(&vf1, &vt1);
    graph_ver_seg_ready_[T] = true;
    std::fprintf(stderr, "[qwen4-sm75] Captured v12 11-Segment T=%d Tiered Verify Graphs (%zu nodes | VRAM: %.0f -> %.0f MiB)\n",
                 T, tot_nodes, vf0 / 1048576.0, vf1 / 1048576.0);
    return true;
}

void Qwen4Sm75Engine::warmup_tiered_seg_graphs() {
    if (!tiered_kv_.is_ready() || !cfg_.use_graphs) return;
    std::string gerr;
    // Capture & warm-launch 11-seg T=1, T=4, T=8, T=16 (and T=12 if ample VRAM) Tiered graphs ONCE during serve warmup
    // so first real long-context page boundary has 0 WDDM JIT/residency stutter (gt50 = 0) AND wide trees fire on 262K Lossless!
    if (ensure_graph_t1_seg(gerr)) {
        for (int seg = 0; seg <= N_QSA; ++seg) cudaGraphLaunch(graph_t1_seg_[seg], s_);
        cudaStreamSynchronize(s_);
    }
    const bool cold_capped = (cfg_.cold_exp_ram_pct > 0);
    for (int wt : {4, 8, 16}) {
        if (cold_capped && wt > 8) continue;
        if (ensure_graph_ver_seg(wt, gerr)) {
            for (int seg = 0; seg <= N_QSA; ++seg) cudaGraphLaunch(graph_ver_seg_[wt][seg], s_);
            cudaStreamSynchronize(s_);
        }
    }
    if (!cold_capped) {
        size_t vf_c4 = 0, vt_c4 = 0;
        cudaMemGetInfo(&vf_c4, &vt_c4);
        const size_t min_for_12 = d_pf_slab_ ? (160ULL << 20) : (520ULL << 20);
        if (vf_c4 >= min_for_12) {
            if (!graph_ver_[12]) ensure_graph_spec(12, gerr);
            if (ensure_graph_ver_seg(12, gerr)) {
                for (int seg = 0; seg <= N_QSA; ++seg) cudaGraphLaunch(graph_ver_seg_[12][seg], s_);
                cudaStreamSynchronize(s_);
            }
        }
    }
}

bool Qwen4Sm75Engine::ensure_graph_spec(int T, std::string& err) {
    if (graph_ver_[T]) return true;
    // Capture Verify Graph
    CK_RET(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal), "begin capture spec");
    record_forward(T, false, true, true, s_);
    cudaGraph_t g = nullptr;
    CK_RET(cudaStreamEndCapture(s_, &g), "end capture spec");
    size_t nnodes = 0;
    cudaGraphGetNodes(g, nullptr, &nnodes);
    CK_RET(cudaGraphInstantiate(&graph_ver_[T], g, 0), "instantiate spec");
    cudaGraphDestroy(g);
    CK_RET(cudaGraphUpload(graph_ver_[T], s_), "upload spec");

    // Capture shared Commit Graph once (independent of T -> saves 7-14 redundant WDDM CUDA Graph Execs!)
    if (!graph_com_) {
        CK_RET(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal), "begin capture commit");
        record_commit(s_);
        cudaGraph_t gc = nullptr;
        CK_RET(cudaStreamEndCapture(s_, &gc), "end capture commit");
        CK_RET(cudaGraphInstantiate(&graph_com_, gc, 0), "instantiate commit");
        cudaGraphDestroy(gc);
        CK_RET(cudaGraphUpload(graph_com_, s_), "upload commit");
    }
    CK_RET(cudaStreamSynchronize(s_), "sync spec upload");
    std::fprintf(stderr, "[qwen4-sm75] Captured T=%d Verify CUDA Graph (%zu nodes)\n", T, nnodes);
    return true;
}

bool Qwen4Sm75Engine::ensure_prefill_slab() {
    if (d_pf_slab_) return true;
    auto layout_pf = [&](AllocCursor& c, int cap_T, bool alias_taps, int gdn_sub_T) {
        const int sub_T     = std::min(cap_T, gdn_sub_T);
        const int ple_sub_T = std::min(sub_T, 408);
        // Keep pf_x0_ and pf_ple_emb_ strictly contiguous so pf_taps_packed_ can alias them if VRAM is tight!
        pf_x0_          = c.take<float>((size_t)cap_T * D);
        pf_ple_emb_     = c.take<float>((size_t)cap_T * D);
        pf_R_           = c.take<float>((size_t)cap_T * HD);
        pf_xn_h_        = c.take<half>((size_t)cap_T * HD);
        pf_inj_         = c.take<float>((size_t)cap_T * HC);
        pf_mixed_       = c.take<float>((size_t)cap_T * D);
        if (alias_taps && cap_T >= 512) {
            pf_taps_cap_    = (cap_T >= 1024) ? 256 : 128;
            pf_taps_packed_ = pf_x0_;
        } else {
            pf_taps_cap_    = cap_T;
            pf_taps_packed_ = c.take<float>((size_t)cap_T * 5 * D);
        }

        auto alloc_qa_in = [&](AllocCursor& ac, QuantAct& qa, int maxT, int maxK, bool with_s16 = false) {
            qa.max_T = maxT; qa.max_K = maxK;
            qa.q_dp  = ac.take<int8_t>((size_t)maxT * maxK);
            qa.q_tc  = nullptr; // v12 Phase 3C: HMMA prefill reads q_dp directly -> saves 18 MiB VRAM & dead q_tc writes!
            qa.ds    = ac.take<float2>((size_t)maxT * (maxK / 32));
            qa.q_s16 = with_s16 ? ac.take<int16_t>((size_t)maxT * (maxK / 32)) : nullptr;
            qa.is_sb256 = false;
        };
        alloc_qa_in(c, pf_act_hd_,   cap_T, HD);
        alloc_qa_in(c, pf_act_lr_,   cap_T, LR);
        alloc_qa_in(c, pf_act_d_,    cap_T, D, true);
        alloc_qa_in(c, pf_act_512_,  cap_T, I_MOE);

        const size_t union_base = align256(c.pos);
        size_t union_end = union_base;

        {
            AllocCursor u{union_base, c.base};
            pf_down_inj_ = u.take<float>((size_t)cap_T * 260);
            if (u.pos > union_end) union_end = u.pos;
        }
        {
            AllocCursor u{union_base, c.base};
            pf_ple_kv_    = u.take<float>((size_t)ple_sub_T * (HD + D));
            pf_ple_gated_ = u.take<float>((size_t)ple_sub_T * HD);
            pf_ple_normg_ = u.take<float>((size_t)ple_sub_T * HD);
            if (u.pos > union_end) union_end = u.pos;
        }
        {
            AllocCursor u{union_base, c.base};
            const int max_ch = (sub_T + 63) / 64;
            pf_gdn_ab_    = u.take<float>((size_t)cap_T * 2 * GDN_HV);
            pf_gdn_qkvz_  = u.take<float>((size_t)sub_T * 12288);
            const size_t qkv_off = align256(u.pos);
            pf_gdn_qkv_   = u.take<float>((size_t)sub_T * HD);
            pf_gdn_gate_  = u.take<float>((size_t)sub_T * GDN_HV);
            pf_gdn_beta_  = u.take<float>((size_t)sub_T * GDN_HV);
            pf_gdn_y_     = u.take<float>((size_t)sub_T * 4096);
            pf_gdn_ss_    = u.take<float>((size_t)GDN_HV * sub_T * 8);
            // v15 Canto VIII: pf_block_out_ is written in gdn_out AFTER pf_gdn_qkv_ is dead (saves 6.4 MiB!)
            {
                AllocCursor ub{qkv_off, c.base};
                pf_block_out_ = ub.take<float>((size_t)sub_T * D);
            }
            // v15 Canto VIII: pf_act_4096_ is written in k_gdn_wy_norm_quant AFTER pf_wy_ is dead (saves 3.8 MiB!)
            const size_t wy_off = align256(u.pos);
            pf_wy_.W      = u.take<half>((size_t)GDN_HV * max_ch * 64 * 128);
            pf_wy_.U0     = u.take<half>((size_t)GDN_HV * max_ch * 64 * 128);
            pf_wy_.L      = u.take<half>((size_t)GDN_HV * max_ch * 64 * 64);
            pf_wy_.sc     = u.take<float>((size_t)GDN_HV * max_ch * 128);
            {
                AllocCursor ua{wy_off, c.base};
                alloc_qa_in(ua, pf_act_4096_, sub_T, 4096, true);
                if (ua.pos > u.pos) u.pos = ua.pos;
            }
            if (u.pos > union_end) union_end = u.pos;
        }
        {
            // v11 Phase 1B: Full-T=1024 QSA Union (77.1 MiB <= 82.2 MiB MoE Union -> 0 extra VRAM, 4x less PCIe DMA!)
            AllocCursor u{union_base, c.base};
            pf_qsa_qkv_  = u.take<float>((size_t)cap_T * 9216);
            pf_qsa_qrot_ = u.take<float>((size_t)cap_T * 4096);
            pf_qsa_out_  = nullptr; // dead float32 store skipped in k_qsa_merge_gate_quant!
            const int scr_rows = std::max(cap_T, (cap_T >= 256) ? 1024 : (cap_T * 4));
            pf_qsa_scr_  = u.take<float>((size_t)scr_rows * QSA_NH * (QSA_HD + 2));
            alloc_qa_in(u, pf_qsa_act_4096_, cap_T, 4096, true);
            pf_qsa_block_out_ = pf_qsa_scr_; // 8 MiB <= 16.125 MiB (pf_qsa_scr_ dead after merge!)
            if (u.pos > union_end) union_end = u.pos;
        }
        {
            AllocCursor u{union_base, c.base};
            const int max_p = cap_T * TOP_K;
            pf_rlogits_            = u.take<float>((size_t)cap_T * (N_EXP + 1));
            pf_topk_ids_           = u.take<int32_t>((size_t)cap_T * TOP_K);
            pf_topk_w_             = u.take<float>((size_t)cap_T * TOP_K);
            pf_sh_gate_            = u.take<float>(cap_T);
            pf_sh_gu_              = u.take<float>((size_t)cap_T * 2 * I_MOE);
            pf_sh_y_               = u.take<float>((size_t)cap_T * D);
            pf_moe_plan_.n_unique  = u.take<int32_t>(1);
            pf_moe_plan_.uniq_exp  = u.take<int32_t>(N_EXP);
            pf_moe_plan_.grp_start = u.take<int32_t>(N_EXP + 1);
            pf_moe_plan_.grp_count = u.take<int32_t>(N_EXP);
            pf_moe_plan_.pair_tok  = u.take<int32_t>(max_p);
            pf_moe_plan_.pair_slot = u.take<int32_t>(max_p);
            pf_moe_plan_.max_tiles   = (cap_T > 1088) ? 768 : 512;
            pf_moe_plan_.n_tiles     = u.take<int32_t>(1);
            pf_moe_plan_.tile_g      = u.take<int32_t>(pf_moe_plan_.max_tiles);
            pf_moe_plan_.tile_toff   = u.take<int32_t>(pf_moe_plan_.max_tiles);
            pf_moe_plan_.n_tiles48   = u.take<int32_t>(1);
            pf_moe_plan_.tile_g48    = u.take<int32_t>(pf_moe_plan_.max_tiles);
            pf_moe_plan_.tile_toff48 = u.take<int32_t>(pf_moe_plan_.max_tiles);
            pf_moe_plan_.dn_x_dp   = u.take<int8_t>((size_t)max_p * I_MOE);
            pf_moe_plan_.dn_x_ds   = u.take<float2>((size_t)max_p * (I_MOE / 32));
            if (!cpu_moe_.ready()) {
                pf_moe_plan_.dn_out   = nullptr;
                pf_moe_plan_.dn_out_h = u.take<half>((size_t)max_p * D); // v12 Phase 1: FP16 dn_out (-32 MiB VRAM, -2.68 GB R/W!)
            } else {
                pf_moe_plan_.dn_out   = u.take<float>((size_t)max_p * D);
                pf_moe_plan_.dn_out_h = nullptr;
            }
            if (u.pos > union_end) union_end = u.pos;
        }
        c.pos = union_end;
    };

    size_t vfree = 0, vtot = 0;
    cudaMemGetInfo(&vfree, &vtot);
    int req_T = std::min(PREFILL_T, std::max(MAX_T, cfg_.prefill_chunk));
    if (cpu_moe_.ready()) req_T = std::min(req_T, CpuMoeMailbox::kMaxT);
    int chosen_T = 0;
    int chosen_sub_T = PREFILL_SUB_T;
    bool chosen_alias = false;
    AllocCursor c1;
    // Prefer full-width pf_taps_packed_ + single-pass 816t GDN; gracefully step to sub_T=408 (129.7 MiB!) BEFORE dropping from 816 -> 480!
    // All fallback chunk sizes (816, 480, 240, 120) are multiples of 24 so Pillar I Unified Single-Pass QSA Prefill NEVER disables!
    for (int cand : {req_T, 1296, 816, 480, 240, 120}) {
        if (cand > req_T || cand <= MAX_T) continue;
        // If 11-seg Tiered graphs are already pre-captured during serve warmup:
        // - sub_T=816 (162-194 MiB) requires >=448 MiB post-slab headroom (Crazy 262K & roomy configs)
        // - sub_T=408 (101-130 MiB) requires >=128 MiB post-slab headroom -> deterministically selects Prefill-816 on Lossless 262K
        //   even under +/-60 MiB WDDM/DWM VRAM jitter (129.7+128=257.7 MiB vs 315-345 MiB free -> leaves ~150-190 MiB clean free VRAM!)
        const bool segs_pre = graph_ver_seg_ready_[8] && graph_t1_seg_ready_;
        const int sub_cands[2] = { std::min(cand, PREFILL_SUB_T), std::min(cand, 408) };
        for (int si = 0; si < 2 && chosen_T == 0; ++si) {
            if (si > 0 && sub_cands[si] == sub_cands[0]) continue;
            const size_t guard = (cand >= 1024) ? ((segs_pre ? 320ULL : 384ULL) << 20)
                               : ((cand >= 512) ? ((sub_cands[si] > 408 ? 448ULL : (segs_pre ? 128ULL : 288ULL)) << 20)
                               : ((cand >= 240) ? ((segs_pre ? 128ULL : 256ULL) << 20) : ((segs_pre ? 112ULL : 192ULL) << 20)));
            for (bool al : {false, true}) {
                if (al && cand < 512) continue;
                const size_t eff_guard = (cand >= 512 && sub_cands[si] <= 408 && segs_pre && tiered_kv_.is_ready())
                                             ? ((al ? 112ULL : 128ULL) << 20)
                                             : guard;
                AllocCursor ct;
                layout_pf(ct, cand, al, sub_cands[si]);
                if (vfree >= ct.pos + eff_guard) {
                    chosen_T = cand; chosen_sub_T = sub_cands[si]; chosen_alias = al; c1 = ct;
                    break;
                }
            }
        }
        if (chosen_T > 0) break;
    }
    if (chosen_T == 0) {
        std::fprintf(stderr, "[qwen4-sm75] Skipping Large-Chunk Prefill slab (only %.1f MiB VRAM free -> avoiding WDDM paging)\n",
                     vfree / 1048576.0);
        return false;
    }
    if (cudaMalloc(&d_pf_slab_, c1.pos) != cudaSuccess) {
        d_pf_slab_ = nullptr;
        return false;
    }
    pf_cap_T_ = chosen_T;
    pf_sub_T_ = chosen_sub_T;
    AllocCursor c2{0, d_pf_slab_};
    layout_pf(c2, pf_cap_T_, chosen_alias, pf_sub_T_);

    bool pin_ok = (cudaHostAlloc(&h_pf_pos0_pin_, 8 * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess);
    for (int i = 0; i < 2 && pin_ok; ++i) {
        pin_ok = (cudaHostAlloc(&h_pf_x0_pin_[i],  (size_t)pf_cap_T_ * D * 4, cudaHostAllocDefault) == cudaSuccess)
              && (cudaHostAlloc(&h_pf_ple_pin_[i], (size_t)pf_cap_T_ * D * 4, cudaHostAllocDefault) == cudaSuccess)
              && (cudaEventCreateWithFlags(&ev_pf_h2d_[i], cudaEventDisableTiming) == cudaSuccess);
    }
    if (!pin_ok) {
        for (int i = 0; i < 2; ++i) {
            if (h_pf_x0_pin_[i])  { cudaFreeHost(h_pf_x0_pin_[i]);  h_pf_x0_pin_[i]  = nullptr; }
            if (h_pf_ple_pin_[i]) { cudaFreeHost(h_pf_ple_pin_[i]); h_pf_ple_pin_[i] = nullptr; }
            if (ev_pf_h2d_[i])    { cudaEventDestroy(ev_pf_h2d_[i]); ev_pf_h2d_[i] = nullptr; }
        }
        if (h_pf_pos0_pin_) { cudaFreeHost(h_pf_pos0_pin_); h_pf_pos0_pin_ = nullptr; }
        cudaFree(d_pf_slab_); d_pf_slab_ = nullptr;
        pf_cap_T_ = 0;
        return false;
    }
    std::fprintf(stderr, "[qwen4-sm75] Allocated v11 Phase 1 Prefill-%d slab (sub_T=%d, taps_cap=%d): %.1f MiB VRAM (free=%.2f GiB)\n",
                 pf_cap_T_, pf_sub_T_, pf_taps_cap_, c1.pos / 1048576.0, (vfree - c1.pos) / 1073741824.0);
    return true;
}

bool Qwen4Sm75Engine::ensure_graph_pf(bool need_taps, std::string& err) {
    int idx = need_taps ? 1 : 0;
    if (graph_pf_[idx]) return true;
    CK_RET(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal), "begin capture pf");
    record_prefill_chunk(pf_cap_T_, need_taps, s_);
    cudaGraph_t g = nullptr;
    CK_RET(cudaStreamEndCapture(s_, &g), "end capture pf");
    size_t nnodes = 0;
    cudaGraphGetNodes(g, nullptr, &nnodes);
    CK_RET(cudaGraphInstantiate(&graph_pf_[idx], g, 0), "instantiate pf");
    cudaGraphDestroy(g);
    CK_RET(cudaGraphUpload(graph_pf_[idx], s_), "upload pf");
    CK_RET(cudaStreamSynchronize(s_), "sync pf upload");
    std::fprintf(stderr, "[qwen4-sm75] Captured Prefill-%d CUDA Graph (taps=%d, %zu nodes)\n",
                 pf_cap_T_, idx, nnodes);
    return true;
}

bool Qwen4Sm75Engine::ensure_graph_pf_seg(bool need_taps, std::string& err) {
    int idx = need_taps ? 1 : 0;
    if (graph_pf_seg_ready_[idx]) return true;
    if (graph_pf_seg_tried_[idx]) return false;
    graph_pf_seg_tried_[idx] = true;
    size_t vf0 = 0, vt0 = 0;
    cudaMemGetInfo(&vf0, &vt0);
    const size_t min_free = need_taps ? (360ULL << 20) : (112ULL << 20);
    if (vf0 < min_free) {
        std::fprintf(stderr, "[qwen4-sm75] Skipping 11-seg Tiered Prefill-%d CUDA Graphs (taps=%d, only %.0f MiB free -> avoiding WDDM paging)\n",
                     pf_cap_T_, idx, vf0 / 1048576.0);
        return false;
    }
    size_t tot_nodes = 0;
    for (int seg = 0; seg <= N_QSA; ++seg) {
        CK_RET(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal), "begin capture pf_seg");
        record_prefill_chunk(pf_cap_T_, need_taps, s_, 0, false, seg);
        cudaGraph_t g = nullptr;
        CK_RET(cudaStreamEndCapture(s_, &g), "end capture pf_seg");
        size_t nn = 0;
        cudaGraphGetNodes(g, nullptr, &nn);
        tot_nodes += nn;
        CK_RET(cudaGraphInstantiate(&graph_pf_seg_[idx][seg], g, 0), "instantiate pf_seg");
        cudaGraphDestroy(g);
        CK_RET(cudaGraphUpload(graph_pf_seg_[idx][seg], s_), "upload pf_seg");
    }
    CK_RET(cudaStreamSynchronize(s_), "sync pf_seg upload");
    graph_pf_seg_ready_[idx] = true;
    std::fprintf(stderr, "[qwen4-sm75] v13 Captured 11-seg Tiered Prefill-%d CUDA Graphs (taps=%d, %zu total nodes)\n",
                 pf_cap_T_, idx, tot_nodes);
    return true;
}

void Qwen4Sm75Engine::launch_prefill_tiered_graphed(int T, bool need_taps, cudaStream_t st, int pos0_val, bool is_last_chunk) {
    const int idx = need_taps ? 1 : 0;
    const int kv_cap = kv_cap_toks();
    const int tring  = tiered_ring();
    const int pf_past_blks = pos0_val >> 6;
    const int pf_tail_b1   = (pos0_val + T - 1) >> 6;
    const bool pf_track1_stream = tiered_kv_.is_ready() && (pf_past_blks > 0) &&
                                  (pf_tail_b1 >= TieredKvManager::kSinkBlks + TieredKvManager::kLocalRing) &&
                                  !(cfg_.pf_sparse_k > 0 && !is_last_chunk && pf_past_blks > cfg_.pf_sparse_k + 34);
    const int pf_n_batches = (pf_past_blks + 255) >> 8;
    const int pf_prestage  = pf_track1_stream ? std::min(2, pf_n_batches) : 0;

    auto prestage_qi = [&](int qi_next) {
        if (pf_prestage <= 0) return;
        constexpr int kBatch = 256;
        tiered_kv_.stage_prefill_batch_h2d(qi_next, 0, std::min(kBatch, pf_past_blks),
                                           TieredKvManager::kDistStart, 0);
        tiered_kv_.record_dma_event(0);
        if (pf_prestage >= 2) {
            tiered_kv_.stage_prefill_batch_h2d(qi_next, kBatch, std::min(kBatch, pf_past_blks - kBatch),
                                               TieredKvManager::kDistStart + kBatch, 1);
            tiered_kv_.record_dma_event(1);
        }
    };

    prestage_qi(0);
    cudaGraphLaunch(graph_pf_seg_[idx][0], st);
    for (int qi = 0; qi < N_QSA; ++qi) {
        const LayerWeights& lw = layers_[qi * 4 + 3];
        tiered_kv_.wait_flush_layer_on_compute(qi, st);
        op_qsa_norm_rope_kv_append(pf_qsa_qkv_, lw.d_q_norm, lw.d_k_norm, pf_qsa_qrot_,
                                   d_qsa_k_[qi], d_qsa_v_[qi], d_pos0_, T, kv_cap,
                                   QSA_NH, QSA_NKV, QSA_HD, QSA_ROT, ROPE_THETA, EPS, st, nullptr, cfg_.kv_qmode, tring);
        pf_qsa_act_4096_.is_sb256 = (T >= 17 && lw.qsa_out.fmt != Sm75Format::Q8 && lw.qsa_out.fmt != Sm75Format::Q4_0);
        run_qsa_prefill_tiered(qi, pos0_val, T, pf_qsa_qrot_, pf_qsa_qkv_, d_pos0_,
                               pf_qsa_scr_, pf_qsa_out_, pf_qsa_act_4096_, st, is_last_chunk, pf_prestage);
        if (qi + 1 < N_QSA) prestage_qi(qi + 1);
        cudaGraphLaunch(graph_pf_seg_[idx][qi + 1], st);
    }
}

void Qwen4Sm75Engine::run_qsa_prefill_tiered(int qi, int sub_pos0, int tc,
                                             const float* q_rot, const float* qkv_all,
                                             const int32_t* pos_ptr,
                                             float* qsa_scr, float* qsa_out, QuantAct& out_act4096,
                                             cudaStream_t st, bool warm_lru, int prestaged_batches) {
    const int pool_toks = tiered_kv_.pool_toks();
    const int tring     = TieredKvManager::kLocalRing;
    const int b_start   = sub_pos0 >> 6;
    const int b_end     = (sub_pos0 + tc) >> 6;
    const int tail_b1   = (sub_pos0 + tc - 1) >> 6;
    const int cur_blks  = tail_b1 - b_start + 1;
    const int safe_ring = std::max(0, TieredKvManager::kLocalRing - cur_blks);

    const int past_blks = b_start;
    const bool fast_track2 = (past_blks > 0) &&
                             (tail_b1 >= TieredKvManager::kSinkBlks + TieredKvManager::kLocalRing) &&
                             (cfg_.pf_sparse_k > 0 && !warm_lru && past_blks > cfg_.pf_sparse_k + 34) &&
                             (tc % 24 == 0);

    // 1. Update VRAM Quest Min/Max envelopes + async D2H flush for any 64-token blocks completed by this sub-chunk!
    // v18 Pillar III-A: On Track II fast path, defer D2H flush until AFTER resolve_decode_layer so s_dma_ runs
    // H2D immediately with ZERO flush sync bubble, then runs D2H overlapped with QSA attn + next 3 GDN layers!
    if (b_end > b_start) {
        op_qsa_update_k_envelope_single_layer(d_qsa_k_[qi], d_qsa_kmin_[qi], d_qsa_kmax_[qi],
                                              b_start, b_end - b_start, pool_toks,
                                              QSA_NKV, QSA_HD, 1, st, tring);
        if (!fast_track2) {
            tiered_kv_.flush_layer_blocks_d2h(qi, b_start, b_end, st);
            tiered_kv_.record_flush_layer_on_dma(qi);
        }
    }

    bool has_past = false;

    if (past_blks > 0) {
        if (tail_b1 < TieredKvManager::kSinkBlks + TieredKvManager::kLocalRing) {
            // Fast path (context <= 2,304 tok): ALL past blocks 0..past_blks-1 are 100% untouched in GPU Sink+Local Ring (0 DMA!)
            op_qsa_prefill_tiered_pass(q_rot, d_qsa_k_[qi], d_qsa_v_[qi], pool_toks, sub_pos0, tc,
                                       0, past_blks, /*pass_mode=*/2, /*accumulate=*/false,
                                       QSA_NH, QSA_NKV, QSA_HD, qsa_scr, st);
            has_past = true;
        } else if (cfg_.pf_sparse_k > 0 && !warm_lru && past_blks > cfg_.pf_sparse_k + 34) {
            // v17 Pillar I / v18 Pillar III (Track II): 640-Slot GPU Hot-LRU Miss-Only DMA + Single-Pass Unified IMMA+HMMA Prefill!
            // Final chunk (warm_lru=is_last_chunk) runs 100% Exact Track I streaming FlashAttention (+0.25s) for 100% Task A/B/C recall!
            const int max_k_lru = std::max(32, (tiered_kv_.dist_cap() - 32) / 2);
            const int k_req     = std::min({cfg_.pf_sparse_k, 240, max_k_lru});
            int32_t* bl_qi      = d_qsa_blk_list_    + (size_t)qi * QSA_NKV * 512;
            int32_t* nb_qi      = d_qsa_n_blks_      + (size_t)qi * QSA_NKV;
            op_qsa_sparse_select_multi_q(q_rot, tc, d_qsa_kmin_[qi], d_qsa_kmax_[qi], pos_ptr,
                                         d_qsa_sparse_scores_, bl_qi, nb_qi,
                                         k_req, QSA_NH, QSA_NKV, QSA_HD, st, k_req, false, cfg_.max_ctx);
            if (tc % 24 == 0) {
                int32_t* sl_qi = d_qsa_slot_list_   + (size_t)qi * QSA_NKV * 512;
                int32_t* sn_qi = d_qsa_slot_n_blks_ + (size_t)qi * QSA_NKV;
                op_tiered_try_resolve(pos_ptr, tiered_kv_.max_blks(), tiered_kv_.d_slot_of_blk(qi),
                                      bl_qi, nb_qi, sl_qi, sn_qi, tiered_kv_.d_miss_cnt(), st, safe_ring);
                cudaMemcpyAsync(tiered_kv_.h_miss_cnt(), tiered_kv_.d_miss_cnt(), sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                tiered_kv_.enqueue_req_d2h(qi, bl_qi, nb_qi, st);
                const size_t scr_bytes = (size_t)std::max(pf_cap_T_, (pf_cap_T_ >= 256) ? 1024 : (pf_cap_T_ * 4)) * QSA_NH * (QSA_HD + 2) * sizeof(float);
                tiered_kv_.finish_gpu_try_resolve(qi, sub_pos0, bl_qi, nb_qi, sl_qi, sn_qi, st, safe_ring,
                                                  qsa_scr, scr_bytes, /*req_already_copied=*/true);
                op_qsa_prefill_attn_gate_quant(q_rot, qkv_all, d_qsa_k_[qi], d_qsa_v_[qi], pos_ptr,
                                               tc, pool_toks, QSA_NH, QSA_NKV, QSA_HD,
                                               qsa_scr, qsa_out, out_act4096, st, 1, sl_qi, sn_qi, tring);
                if (b_end > b_start) {
                    // finish_gpu_try_resolve already synced `st` (so KV append finished); run D2H on s_dma_ overlapped with QSA attn + 3 GDN layers!
                    tiered_kv_.flush_layer_blocks_d2h(qi, b_start, b_end, st, /*sync_compute=*/false);
                    tiered_kv_.record_flush_layer_on_dma(qi);
                }
                return;
            }
            const int loc_lo = std::max(TieredKvManager::kSinkBlks, past_blks - safe_ring);
            const int loc_n  = past_blks - loc_lo;
            cudaMemcpyAsync(h_pf_sp_n_,    nb_qi, (size_t)QSA_NKV * sizeof(int32_t),       cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(h_pf_sp_blks_, bl_qi, (size_t)QSA_NKV * 512 * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);

            // Merge unique distant blocks [2 .. loc_lo) across both KV heads (capped at 256 blocks = 16,384 distant tok)
            int32_t dist_blks[256];
            int n_dist = 0;
            int32_t raw_cands[512];
            int n_raw = 0;
            for (int kvh = 0; kvh < QSA_NKV; ++kvh) {
                const int nb = std::min(h_pf_sp_n_[kvh], 512);
                const int32_t* src = h_pf_sp_blks_ + (size_t)kvh * 512;
                for (int i = 0; i < nb && n_raw < 512; ++i) {
                    const int b = src[i];
                    if (b >= TieredKvManager::kSinkBlks && b < loc_lo) raw_cands[n_raw++] = b;
                }
            }
            if (n_raw > 0) {
                std::sort(raw_cands, raw_cands + n_raw);
                for (int i = 0; i < n_raw && n_dist < 256; ++i) {
                    if (i == 0 || raw_cands[i] != raw_cands[i - 1]) dist_blks[n_dist++] = raw_cands[i];
                }
            }
            if (n_dist > 0) {
                tiered_kv_.stage_sparse_list_h2d(qi, dist_blks, n_dist, TieredKvManager::kDistStart);
                tiered_kv_.record_dma_event(0);
                tiered_kv_.wait_dma_on_compute(0, st);
            }
            // Pass A: Pinned Sink [0..1]
            op_qsa_prefill_tiered_pass(q_rot, d_qsa_k_[qi], d_qsa_v_[qi], pool_toks, sub_pos0, tc,
                                       0, TieredKvManager::kSinkBlks, /*pass_mode=*/0, /*accumulate=*/false,
                                       QSA_NH, QSA_NKV, QSA_HD, qsa_scr, st);
            // Pass B: Selected Distant Blocks [36 .. 36 + n_dist)
            if (n_dist > 0) {
                op_qsa_prefill_tiered_pass(q_rot, d_qsa_k_[qi], d_qsa_v_[qi], pool_toks, sub_pos0, tc,
                                           TieredKvManager::kDistStart, n_dist, /*pass_mode=*/0, /*accumulate=*/true,
                                           QSA_NH, QSA_NKV, QSA_HD, qsa_scr, st);
                tiered_kv_.record_comp_event(0, st);
                tiered_kv_.wait_comp_on_dma(0);
            }
            // Pass C: Intact Local Ring [loc_lo .. past_blks)
            if (loc_n > 0) {
                op_qsa_prefill_tiered_pass(q_rot, d_qsa_k_[qi], d_qsa_v_[qi], pool_toks, sub_pos0, tc,
                                           loc_lo, loc_n, /*pass_mode=*/2, /*accumulate=*/true,
                                           QSA_NH, QSA_NKV, QSA_HD, qsa_scr, st);
            }
            has_past = true;
        } else {
            // v10 Pillar 3A / v12 Phase 2 (Track I): 100% Exact Double-Buffered Streaming FlashAttention over ALL [0 .. past_blks)!
            // Uses slots [36..291] (buf 0) and [292..547] (buf 1) overlapped 100% between Stream 1 H2D DMA & Stream 0 IMMA+HMMA!
            // When prestaged_batches >= 1 (up to 2), batch 0 (& batch 1) were already staged on s_dma_ 3 GDN layers (~22 ms) earlier!
            constexpr int kBatch = 256;
            const int slot_base[2] = { TieredKvManager::kDistStart, TieredKvManager::kDistStart + kBatch };
            const int n_batches = (past_blks + kBatch - 1) / kBatch;

            if (prestaged_batches >= 1) {
                for (int bi = 0; bi < n_batches; ++bi) {
                    const int buf = bi & 1;
                    const int nb  = std::min(kBatch, past_blks - bi * kBatch);
                    tiered_kv_.wait_dma_on_compute(buf, st);
                    op_qsa_prefill_tiered_pass(q_rot, d_qsa_k_[qi], d_qsa_v_[qi], pool_toks, sub_pos0, tc,
                                               slot_base[buf], nb, /*pass_mode=*/0, /*accumulate=*/(bi > 0),
                                               QSA_NH, QSA_NKV, QSA_HD, qsa_scr, st);
                    tiered_kv_.record_comp_event(buf, st);
                    if (bi + prestaged_batches < n_batches) {
                        const int next_bi = bi + prestaged_batches;
                        const int nbuf    = next_bi & 1;
                        const int n_nb    = std::min(kBatch, past_blks - next_bi * kBatch);
                        tiered_kv_.wait_comp_on_dma(nbuf);
                        tiered_kv_.stage_prefill_batch_h2d(qi, next_bi * kBatch, n_nb, slot_base[nbuf], nbuf);
                        tiered_kv_.record_dma_event(nbuf);
                    }
                }
            } else {
                // Fallback when called without lookahead pre-staging
                tiered_kv_.stage_prefill_batch_h2d(qi, 0, std::min(kBatch, past_blks), slot_base[0], 0);
                tiered_kv_.record_dma_event(0);

                for (int bi = 0; bi < n_batches; ++bi) {
                    const int buf = bi & 1;
                    const int nb  = std::min(kBatch, past_blks - bi * kBatch);
                    if (bi + 1 < n_batches) {
                        const int nbuf = buf ^ 1;
                        const int n_nb = std::min(kBatch, past_blks - (bi + 1) * kBatch);
                        if (bi >= 1) tiered_kv_.wait_comp_on_dma(nbuf);
                        tiered_kv_.stage_prefill_batch_h2d(qi, (bi + 1) * kBatch, n_nb, slot_base[nbuf], nbuf);
                        tiered_kv_.record_dma_event(nbuf);
                    }
                    tiered_kv_.wait_dma_on_compute(buf, st);
                    op_qsa_prefill_tiered_pass(q_rot, d_qsa_k_[qi], d_qsa_v_[qi], pool_toks, sub_pos0, tc,
                                               slot_base[buf], nb, /*pass_mode=*/0, /*accumulate=*/(bi > 0),
                                               QSA_NH, QSA_NKV, QSA_HD, qsa_scr, st);
                    tiered_kv_.record_comp_event(buf, st);
                }
            }
            // Ensure s_dma_ does not overwrite either pool half for a later layer before IMMA+HMMA finishes reading it!
            tiered_kv_.wait_comp_on_dma(0);
            if (n_batches > 1) tiered_kv_.wait_comp_on_dma(1);
            has_past = true;
        }
    }

    // 3. Final causal Local Ring tail covering [(sub_pos0 & ~63) .. sub_pos0 + tc - 1] + exact FP32 online merge!
    op_qsa_prefill_tiered_pass(q_rot, d_qsa_k_[qi], d_qsa_v_[qi], pool_toks, sub_pos0, tc,
                               0, 0, /*pass_mode=*/1, /*accumulate=*/has_past,
                               QSA_NH, QSA_NKV, QSA_HD, qsa_scr, st);
    // v11 Pillar 0: Warm LRU pre-population using final prompt token's query BEFORE merge aliases q_rot -> qsa_out!
    const bool do_warm = warm_lru && (past_blks > TieredKvManager::kSinkBlks + TieredKvManager::kLocalRing);
    int32_t* bl_qi = d_qsa_blk_list_    + (size_t)qi * QSA_NKV * 512;
    int32_t* nb_qi = d_qsa_n_blks_      + (size_t)qi * QSA_NKV;
    int32_t* pg_qi = d_qsa_sparse_page_ + (size_t)qi * QSA_NKV;
    if (do_warm) {
        cudaMemsetAsync(pg_qi, 0xFF, (size_t)QSA_NKV * sizeof(int32_t), st);
        const float* q_last = q_rot + (size_t)(tc - 1) * QSA_NH * QSA_HD;
        op_qsa_sparse_select(q_last, d_qsa_kmin_[qi], d_qsa_kmax_[qi], pos_ptr,
                             pg_qi, d_qsa_sparse_scores_, bl_qi, nb_qi,
                             cfg_.qsa_sparse_k, QSA_NH, QSA_NKV, QSA_HD, st,
                             cfg_.qsa_sparse_max, cfg_.qsa_sparse_adapt, cfg_.max_ctx);
    }
    op_qsa_prefill_tiered_merge(qsa_scr, qkv_all, qsa_out, out_act4096, pos_ptr, tc,
                                QSA_NH, QSA_NKV, QSA_HD, st);
    if (do_warm) {
        int32_t* sl_qi = d_qsa_slot_list_   + (size_t)qi * QSA_NKV * 512;
        int32_t* sn_qi = d_qsa_slot_n_blks_ + (size_t)qi * QSA_NKV;
        tiered_kv_.invalidate_lru_layer(qi);
        tiered_kv_.resolve_decode_layer(qi, sub_pos0, bl_qi, nb_qi, sl_qi, sn_qi, st);
        tiered_lru_warmed_ = true;
    }
}

void Qwen4Sm75Engine::record_prefill_chunk(int T, bool need_taps, cudaStream_t st, int pos0_val, bool is_last_chunk, int seg_idx) {
    const int l_begin = (seg_idx <= 0) ? 0 : (seg_idx * 4 - 1);
    const int l_end   = (seg_idx < 0 || seg_idx >= N_QSA) ? (L - 1) : (seg_idx * 4 + 3);
    bool hc_norm_done = true;
    if (seg_idx <= 0) {
        op_embed_broadcast_norm_quant_f16xn(pf_x0_, pf_R_, layers_[0].hc_attn.d_norm, pf_xn_h_, pf_act_hd_, T, D, EPS, st);
    }

    auto run_hc_pf = [&](const HcLayerWeights& hc, bool has_inj, bool quant_mixed, bool fwht_d = false, bool use_sb256 = false, bool write_mixed = true) {
        if (!hc_norm_done) {
            op_hc_norm_quant_f16xn(pf_R_, hc.d_norm, pf_xn_h_, pf_act_hd_, T, D, EPS, st);
        }
        hc_norm_done = false;
        hc_down_silu_quant_prefill_imma_sm75(hc.down_inj, pf_act_hd_, has_inj ? pf_inj_ : nullptr, pf_act_lr_, T, st);
        if (quant_mixed && use_sb256 && T >= 17) {
            hc_up_mix_sb256_prefill_f16xn_sm75(hc.up, pf_act_lr_, pf_xn_h_, write_mixed ? pf_mixed_ : nullptr, pf_act_d_, T, D, HC, st, fwht_d);
        } else {
            pf_act_d_.is_sb256 = false;
            hc_up_mix_quant_prefill_f16xn_sm75(hc.up, pf_act_lr_, pf_xn_h_, pf_mixed_, quant_mixed ? &pf_act_d_ : nullptr, T, D, HC, st, fwht_d);
        }
    };

    auto slice_qa = [](const QuantAct& qa, int t0, int tc) -> QuantAct {
        QuantAct s = qa;
        s.max_T = tc;
        s.q_dp  = qa.q_dp + (size_t)t0 * qa.max_K;
        s.q_tc  = qa.q_tc ? (qa.q_tc + (size_t)(t0 >> 3) * (qa.max_K >> 4) * 32) : nullptr;
        s.ds    = qa.ds   + (size_t)t0 * (qa.max_K >> 5);
        s.q_s16 = qa.q_s16 ? (qa.q_s16 + (size_t)t0 * (qa.max_K >> 5)) : nullptr;
        return s;
    };

    const int pf_past_blks = pos0_val >> 6;
    const int pf_tail_b1   = (pos0_val + T - 1) >> 6;
    const bool pf_track1_stream = (seg_idx < 0) && tiered_kv_.is_ready() && (pf_past_blks > 0) &&
                                  (pf_tail_b1 >= TieredKvManager::kSinkBlks + TieredKvManager::kLocalRing) &&
                                  !(cfg_.pf_sparse_k > 0 && !is_last_chunk && pf_past_blks > cfg_.pf_sparse_k + 34);
    const int pf_n_batches = (pf_past_blks + 255) >> 8;
    const int pf_prestage  = pf_track1_stream ? std::min(2, pf_n_batches) : 0;

    for (int l = l_begin; l <= l_end; ++l) {
        const LayerWeights& lw = layers_[l];
        const bool is_seg_resume_qsa = (seg_idx > 0 && l == l_begin);
        const bool is_seg_stop_qsa   = (seg_idx >= 0 && seg_idx < N_QSA && l == l_end);
        // v12 Phase 2: Pre-stage batch 0 (& batch 1) for upcoming QSA layer qi = l/4 three GDN layers (~22 ms) ahead!
        if (pf_prestage > 0 && (l & 3) == 0) {
            const int qi_next = l >> 2;
            constexpr int kBatch = 256;
            tiered_kv_.stage_prefill_batch_h2d(qi_next, 0, std::min(kBatch, pf_past_blks),
                                               TieredKvManager::kDistStart, 0);
            tiered_kv_.record_dma_event(0);
            if (pf_prestage >= 2) {
                tiered_kv_.stage_prefill_batch_h2d(qi_next, kBatch, std::min(kBatch, pf_past_blks - kBatch),
                                                   TieredKvManager::kDistStart + kBatch, 1);
                tiered_kv_.record_dma_event(1);
            }
        }
        if (!is_seg_resume_qsa) {
            if (l == 1 && !cfg_.ple_gguf.empty()) {
                const int ple_sub = std::min(pf_sub_T_, 408);
                for (int t0 = 0; t0 < T; t0 += ple_sub) {
                    const int tc = std::min(ple_sub, T - t0);
                    sm75_prefill_matmul(ple_w_.kv_proj, pf_act_d_, pf_ple_emb_ + (size_t)t0 * D, pf_ple_kv_, tc, st);
                    op_ple_postops(pf_ple_kv_, pf_R_ + (size_t)t0 * HD, ple_w_.d_norm_key, ple_w_.d_norm_query, ple_w_.d_norm_conv,
                                   ple_w_.d_conv_w, d_ple_hist_, pf_ple_gated_, pf_ple_normg_,
                                   tc, D, HC, EPS, true, st);
                }
                hc_norm_done = false;
            }

            const Sm75Format attn_fmt = lw.is_qsa ? lw.qsa_qkv.fmt : lw.gdn_qkvz.fmt;
            const bool use_attn_sb256 = (T >= 17) && (attn_fmt != Sm75Format::Q8 && attn_fmt != Sm75Format::Q4_0);
            run_hc_pf(lw.hc_attn, true, true, false, use_attn_sb256, !lw.is_qsa || need_taps);

            if (need_taps && l >= 20 && l <= 36 && (l & 3) == 0) {
                const int tap_idx = (l - 20) >> 2;
                cudaMemcpy2DAsync(pf_taps_packed_ + (size_t)tap_idx * D, (size_t)(5 * D) * 4,
                                  pf_mixed_, (size_t)D * 4, (size_t)D * 4, (size_t)T,
                                  cudaMemcpyDeviceToDevice, st);
            }
        }

        if (!lw.is_qsa) {
            int gi = lw.gdn_idx;
            const float* ab_pre = nullptr;
            if (T >= 32) {
                sm75_prefill_matmul(lw.gdn_ab, pf_act_d_, pf_mixed_, pf_gdn_ab_, T, st);
                ab_pre = pf_gdn_ab_;
            }
            for (int t0 = 0; t0 < T; t0 += pf_sub_T_) {
                const int tc = std::min(pf_sub_T_, T - t0);
                QuantAct sub_d  = slice_qa(pf_act_d_,  t0, tc);
                QuantAct sub_hd = slice_qa(pf_act_hd_, t0, tc);
                sm75_prefill_matmul(lw.gdn_qkvz, sub_d, nullptr, pf_gdn_qkvz_, tc, st);
                op_gdn_preprocess(pf_gdn_qkvz_, (const half*)lw.gdn_ab.d_qs, pf_mixed_ + (size_t)t0 * D, lw.d_conv_w, lw.d_dt_bias, lw.d_ssm_a,
                                  d_gdn_convs_[gi], pf_gdn_qkv_, pf_gdn_gate_, pf_gdn_beta_,
                                  tc, D, GDN_HK, GDN_HV, GDN_S, EPS, true, st, nullptr,
                                  ab_pre ? (ab_pre + (size_t)t0 * (2 * GDN_HV)) : nullptr);
                if (cfg_.wy_gdn && tc >= 32) {
                    pf_act_4096_.is_sb256 = (lw.gdn_out.fmt != Sm75Format::Q8 && lw.gdn_out.fmt != Sm75Format::Q4_0);
                    op_gdn_wy_prefill_norm_quant(d_gdn_states_[gi], pf_gdn_qkv_, pf_gdn_qkvz_, pf_gdn_gate_, pf_gdn_beta_,
                                                 lw.d_ssm_norm, pf_gdn_y_, pf_act_4096_,
                                                 pf_wy_, pf_gdn_ss_, d_bar_state_ + 16,
                                                 tc, GDN_HK, GDN_HV, GDN_S, EPS, st, cfg_.gdn_fp16);
                } else {
                    pf_act_4096_.is_sb256 = false;
                    op_gdn_step_norm_quant(d_gdn_states_[gi], pf_gdn_qkv_, pf_gdn_qkvz_, pf_gdn_gate_, pf_gdn_beta_,
                                           lw.d_ssm_norm, pf_gdn_y_, pf_act_4096_,
                                           pf_gdn_ss_, d_bar_state_ + 16,
                                           tc, GDN_HK, GDN_HV, GDN_S, EPS, true, st, cfg_.gdn_fp16);
                }
                sm75_prefill_matmul(lw.gdn_out, pf_act_4096_, nullptr, pf_block_out_, tc, st);
                op_hc_inject_norm_quant_f16xn(pf_R_ + (size_t)t0 * HD, pf_block_out_, pf_inj_ + (size_t)t0 * HC,
                                              lw.hc_ffn.d_norm, pf_xn_h_ + (size_t)t0 * HD, sub_hd, tc, D, HC, 1, EPS, st);
            }
            hc_norm_done = true;
        } else {
            // v11 Phase 1B: Full-T (up to 1024) single-pass QSA Prefill!
            int qi = lw.qsa_idx;
            pf_qsa_act_4096_.is_sb256 = (T >= 17 && lw.qsa_out.fmt != Sm75Format::Q8 && lw.qsa_out.fmt != Sm75Format::Q4_0);
            if (!is_seg_resume_qsa) {
                sm75_prefill_matmul(lw.qsa_qkv, pf_act_d_, nullptr, pf_qsa_qkv_, T, st);
                if (is_seg_stop_qsa) return;
                const int kv_cap = kv_cap_toks();
                const int tring  = tiered_ring();
                if (tiered_kv_.is_ready()) {
                    tiered_kv_.wait_flush_done_on_compute(st);
                }
                op_qsa_norm_rope_kv_append(pf_qsa_qkv_, lw.d_q_norm, lw.d_k_norm, pf_qsa_qrot_,
                                           d_qsa_k_[qi], d_qsa_v_[qi], d_pos0_, T, kv_cap,
                                           QSA_NH, QSA_NKV, QSA_HD, QSA_ROT, ROPE_THETA, EPS, st, nullptr, cfg_.kv_qmode, tring);
                if (tiered_kv_.is_ready()) {
                    run_qsa_prefill_tiered(qi, pos0_val, T, pf_qsa_qrot_, pf_qsa_qkv_, d_pos0_,
                                           pf_qsa_scr_, pf_qsa_out_, pf_qsa_act_4096_, st, is_last_chunk, pf_prestage);
                } else {
                    const bool use_gpu_pf_sparse = (cfg_.pf_sparse_k > 0) && !is_last_chunk &&
                                                   (cfg_.kv_qmode == 1) && (T % 24 == 0) &&
                                                   (d_qsa_kmin_[qi] != nullptr);
                    if (use_gpu_pf_sparse) {
                        // v16 Pillar IV: 100% GPU-Native Zero-Sync Track II Prefill INSIDE Prefill-816 CUDA Graph!
                        int32_t* bl_qi = d_qsa_blk_list_ + (size_t)qi * QSA_NKV * 512;
                        int32_t* nb_qi = d_qsa_n_blks_   + (size_t)qi * QSA_NKV;
                        op_qsa_update_k_envelope_chunk(d_qsa_k_[qi], d_qsa_kmin_[qi], d_qsa_kmax_[qi],
                                                       d_pos0_, T, kv_cap, QSA_NKV, QSA_HD, cfg_.kv_qmode, st, tring);
                        op_qsa_sparse_select_multi_q(pf_qsa_qrot_, T, d_qsa_kmin_[qi], d_qsa_kmax_[qi], d_pos0_,
                                                     d_qsa_sparse_scores_, bl_qi, nb_qi,
                                                     cfg_.pf_sparse_k, QSA_NH, QSA_NKV, QSA_HD, st,
                                                     std::max(cfg_.pf_sparse_k, 320), true, cfg_.max_ctx);
                        op_qsa_prefill_attn_gate_quant(pf_qsa_qrot_, pf_qsa_qkv_, d_qsa_k_[qi], d_qsa_v_[qi], d_pos0_,
                                                       T, kv_cap, QSA_NH, QSA_NKV, QSA_HD,
                                                       pf_qsa_scr_, pf_qsa_out_, pf_qsa_act_4096_, st, cfg_.kv_qmode,
                                                       bl_qi, nb_qi);
                    } else {
                        op_qsa_prefill_attn_gate_quant(pf_qsa_qrot_, pf_qsa_qkv_, d_qsa_k_[qi], d_qsa_v_[qi], d_pos0_,
                                                       T, kv_cap, QSA_NH, QSA_NKV, QSA_HD,
                                                       pf_qsa_scr_, pf_qsa_out_, pf_qsa_act_4096_, st, cfg_.kv_qmode);
                    }
                }
            }
            sm75_prefill_matmul(lw.qsa_out, pf_qsa_act_4096_, nullptr, pf_qsa_block_out_, T, st);
            op_hc_inject_norm_quant_f16xn(pf_R_, pf_qsa_block_out_, pf_inj_,
                                          lw.hc_ffn.d_norm, pf_xn_h_, pf_act_hd_, T, D, HC, 1, EPS, st);
            hc_norm_done = true;
        }

        run_hc_pf(lw.hc_ffn, true, true, lw.fwht_gu, T >= 128);

        const int active_k = cfg_.layer_topk(l);
        router_topk_prefill_sm75(lw.router_sh, pf_mixed_, pf_rlogits_, pf_topk_ids_, pf_topk_w_, pf_sh_gate_,
                                 pf_moe_plan_, T, N_EXP, active_k, st, cfg_.moe_drop_w);
        if (imat_cal_active_) {
            op_imat_accum_gu(pf_mixed_, d_cal_h_gu_ + (size_t)l * D, T, D, st);
        }

        // Kick CPU cold experts BEFORE SharedExpert + Hot MoE -> 100% overlapped with GPU compute!
        if (cpu_moe_.ready()) {
            moe_cpu_kick_grouped(pf_moe_plan_, d_exp_is_cold_ + (size_t)l * N_EXP, pf_act_d_,
                                 d_cpu_mb_, d_cpu_sync_, l, T, D, st);
        }

        // Shared expert via 16x64 TC prefill GEMM (weights loaded once per 64 tokens!)
        sm75_prefill_matmul(lw.shexp_gu, pf_act_d_, nullptr, pf_sh_gu_, T, st);
        op_shexp_swiglu_quant(pf_sh_gu_, pf_act_512_, T, I_MOE, 1, st);
        sm75_prefill_matmul(lw.shexp_dn, pf_act_512_, nullptr, pf_sh_y_, T, st);

        const int max_groups = std::min(T * active_k, N_EXP);
        moe_grouped_gu_swiglu_quant_prefill(lw.d_exp_gu_slab, lw.exp_gu_stride, pf_act_d_, pf_moe_plan_,
                                            T, max_groups, I_MOE, D, st, lw.exp_gu_fmt,
                                            lw.d_exp_gu_off, lw.d_exp_gu_fmt, lw.fwht_dn);
        if (imat_cal_active_) {
            op_imat_accum_dn_router(pf_moe_plan_.dn_x_dp, pf_moe_plan_.dn_x_ds, pf_topk_ids_, pf_topk_w_,
                                    d_cal_h_dn_ + (size_t)l * I_MOE,
                                    d_cal_exp_freq_ + (size_t)l * N_EXP,
                                    d_cal_exp_wsum_ + (size_t)l * N_EXP, T, active_k, I_MOE, st);
        }
        moe_grouped_dn_prefill(lw.d_exp_dn_slab, lw.exp_dn_stride, pf_moe_plan_,
                               T, max_groups, I_MOE, D, st, active_k, lw.exp_dn_fmt,
                               lw.d_exp_dn_off, lw.d_exp_dn_fmt);
        if (cpu_moe_.ready()) {
            moe_cpu_wait_scatter(pf_moe_plan_, d_cpu_mb_, d_cpu_sync_, active_k, D, st);
        }
        const bool fuse_next_norm = (l + 1 < L) && !(l == 0 && !cfg_.ple_gguf.empty());
        if (fuse_next_norm) {
            if (pf_moe_plan_.dn_out_h) {
                op_moe_combine_inject_norm_quant_f16xn_f16dn(pf_R_, pf_moe_plan_.dn_out_h, pf_topk_w_, pf_sh_y_, pf_sh_gate_, pf_inj_,
                                                             layers_[l + 1].hc_attn.d_norm, pf_xn_h_, pf_act_hd_,
                                                             T, D, HC, active_k, 1, EPS, st);
            } else {
                op_moe_combine_inject_norm_quant_f16xn(pf_R_, pf_moe_plan_.dn_out, pf_topk_w_, pf_sh_y_, pf_sh_gate_, pf_inj_,
                                                       layers_[l + 1].hc_attn.d_norm, pf_xn_h_, pf_act_hd_,
                                                       T, D, HC, active_k, 1, EPS, st);
            }
            hc_norm_done = true;
        } else {
            if (pf_moe_plan_.dn_out_h) {
                op_moe_combine_inject_f16dn(pf_R_, pf_moe_plan_.dn_out_h, pf_topk_w_, pf_sh_y_, pf_sh_gate_, pf_inj_,
                                            T, D, HC, active_k, 1, st);
            } else {
                op_moe_combine_inject(pf_R_, pf_moe_plan_.dn_out, pf_topk_w_, pf_sh_y_, pf_sh_gate_, pf_inj_,
                                      T, D, HC, active_k, 1, st, nullptr);
            }
            hc_norm_done = false;
        }
    }
}

bool Qwen4Sm75Engine::prefill(const int32_t* tokens, int n_tokens, int32_t& next_token, double* prefill_ms,
                              const std::function<void(const float* d_taps_packed, int n_ctx, int pos0)>& on_chunk_taps,
                              Top128Row* out_top128, float samp_temp, float rep_penalty,
                              const int32_t* rep_ids, int n_rep) {
    flush_pending_commit();
    CpuColdMoeEngine::StepGuard cpu_guard(cpu_moe_);
    CpuColdMoeEngine::PrefillGuard cpu_pf_guard(cpu_moe_);
    const bool want_samp = (out_top128 != nullptr);
    if (want_samp && !ensure_samp_bufs()) return false;
    int n_rep_eff = 0;
    if (want_samp && rep_penalty > 1.0f + 1e-6f && rep_ids && n_rep > 0) {
        n_rep_eff = std::min(n_rep, MAX_REP_IDS);
        std::memcpy(h_samp_rep_pin_, rep_ids, (size_t)n_rep_eff * sizeof(int32_t));
        cudaMemcpyAsync(d_samp_rep_ids_, h_samp_rep_pin_, (size_t)n_rep_eff * sizeof(int32_t), cudaMemcpyHostToDevice, s_);
    }
    const float inv_temp = (samp_temp > 0.0f) ? (1.0f / samp_temp) : 0.0f;

    auto run_last_samp_from_dR = [&](int src_row) {
        if (src_row > 0) {
            cudaMemcpyAsync(d_R_, d_R_ + (size_t)src_row * HD, (size_t)HD * 4, cudaMemcpyDeviceToDevice, s_);
        }
        op_hc_norm_quant(d_R_, out_hc_.d_norm, d_xn_, act_hd_, 1, D, EPS, s_);
        hc_down_silu_quant_v4_sm75(out_hc_.down_inj, act_hd_, nullptr, act_lr_, d_split_, d_bar_state_, 1, s_);
        hc_up_mix_quant_sm75(out_hc_.up, act_lr_, d_xn_, d_mixed_, &act_d_, 1, D, HC, s_);
        sm75_matmul(lm_head_, act_d_, nullptr, d_samp_logits_, 1, d_split_, s_);
        op_logits_top128_stats(d_samp_logits_, d_samp_rep_ids_, n_rep_eff, nullptr, nullptr,
                               1, V, inv_temp, rep_penalty,
                               d_samp_top_ids_, d_samp_top_vals_, d_samp_stats_, s_);
        cudaMemcpyAsync(h_samp_tids_pin_,  d_samp_top_ids_,  128 * sizeof(int32_t), cudaMemcpyDeviceToHost, s_);
        cudaMemcpyAsync(h_samp_tvals_pin_, d_samp_top_vals_, 128 * sizeof(float),   cudaMemcpyDeviceToHost, s_);
        cudaMemcpyAsync(h_samp_stats_pin_, d_samp_stats_,    3 * sizeof(float),     cudaMemcpyDeviceToHost, s_);
    };

    auto t0 = std::chrono::steady_clock::now();
    tiered_lru_warmed_ = false;
    const int prefill_blk_start = pos_ >> 6;
    const int tap_start_tok = std::max(0, n_tokens - 2048); // DFlash2 ring window = 2048!
    const bool use_pf128 = (cfg_.prefill_chunk > MAX_T) && (n_tokens > MAX_T) && ensure_prefill_slab();

    int done = 0;
    if (use_pf128) {
        const int max_ch = std::min(pf_cap_T_, cfg_.prefill_chunk);
        bool ev_used[2] = {false, false};
        int buf = 0;
        while (done < n_tokens) {
            int chunk = std::min(max_ch, n_tokens - done);
            // If pf_taps_cap_ < pf_cap_T_ (tight-VRAM aliased fallback), apply identical chunk schedule to BOTH
            // NONE and HYB on the final 2,048 tokens so none == hybrid stays 100% bit-exact (diffs = 0)!
            if (pf_taps_cap_ < max_ch && done + chunk > tap_start_tok && chunk > pf_taps_cap_) {
                if (done < tap_start_tok) {
                    int pre = (tap_start_tok - done) & ~15;
                    chunk = (pre > MAX_T) ? pre : std::min(pf_taps_cap_, n_tokens - done);
                } else {
                    chunk = std::min(pf_taps_cap_, n_tokens - done);
                }
            }
            bool need_taps = (on_chunk_taps != nullptr) && (done + chunk > tap_start_tok);
            bool is_last = (done + chunk == n_tokens);

            if (chunk <= MAX_T) {
                if (ev_used[0] || ev_used[1]) { cudaStreamSynchronize(s_); ev_used[0] = ev_used[1] = false; }
                embed_ram_.gather(tokens + done, chunk, h_x0_pin_);
                if (!cfg_.ple_gguf.empty()) ple_ram_.gather(tokens + done, chunk, ple_ctx_, h_ple_pin_);
                h_meta_pin_[0] = pos_;
                cudaMemcpyAsync(d_pos0_, h_meta_pin_, 4, cudaMemcpyHostToDevice, s_);
                cudaMemcpyAsync(d_x0_, h_x0_pin_, (size_t)chunk * D * 4, cudaMemcpyHostToDevice, s_);
                if (!cfg_.ple_gguf.empty()) cudaMemcpyAsync(d_ple_emb_, h_ple_pin_, (size_t)chunk * D * 4, cudaMemcpyHostToDevice, s_);
                if (is_last && want_samp) {
                    record_forward(chunk, true, false, false, s_, 0, /*allow_sparse=*/false, false, /*warm_lru=*/true);
                    run_last_samp_from_dR(chunk - 1);
                } else {
                    record_forward(chunk, true, is_last, false, s_, 0, /*allow_sparse=*/false, false, /*warm_lru=*/is_last);
                    if (is_last) cudaMemcpyAsync(h_meta_pin_ + 32, d_argmax_ + (chunk - 1), 4, cudaMemcpyDeviceToHost, s_);
                }
                cudaStreamSynchronize(s_);
                if (need_taps) {
                    int s0 = std::max(0, tap_start_tok - done);
                    on_chunk_taps(d_taps_packed_ + (size_t)s0 * (5 * D), chunk - s0, pos_ + s0);
                }
            } else {
                // Double-buffered async CPU PLE gather overlapped with GPU Prefill CUDA Graph!
                if (ev_used[buf]) cudaEventSynchronize(ev_pf_h2d_[buf]);
                embed_ram_.gather(tokens + done, chunk, h_pf_x0_pin_[buf]);
                if (!cfg_.ple_gguf.empty()) ple_ram_.gather(tokens + done, chunk, ple_ctx_, h_pf_ple_pin_[buf]);
                h_pf_pos0_pin_[buf * 4 + 0] = pos_;
                h_pf_pos0_pin_[buf * 4 + 1] = pos_ + pf_sub_T_;
                h_pf_pos0_pin_[buf * 4 + 2] = pos_ + 2 * pf_sub_T_;
                h_pf_pos0_pin_[buf * 4 + 3] = pos_ + 3 * pf_sub_T_;
                cudaMemcpyAsync(d_pos0_, h_pf_pos0_pin_ + buf * 4, 16, cudaMemcpyHostToDevice, s_);
                cudaMemcpyAsync(pf_x0_, h_pf_x0_pin_[buf], (size_t)chunk * D * 4, cudaMemcpyHostToDevice, s_);
                if (!cfg_.ple_gguf.empty()) cudaMemcpyAsync(pf_ple_emb_, h_pf_ple_pin_[buf], (size_t)chunk * D * 4, cudaMemcpyHostToDevice, s_);
                cudaEventRecord(ev_pf_h2d_[buf], s_);
                ev_used[buf] = true;

                bool used_graph = false;
                if (chunk == pf_cap_T_ && (!need_taps || pf_taps_cap_ >= pf_cap_T_) && cfg_.use_graphs && !imat_cal_active_) {
                    std::string gerr;
                    if (!tiered_kv_.is_ready()) {
                        // Final chunk under Track II (--pf-sparse > 0) runs exact dense QSA outside graph for 100% Task A/B/C recall!
                        if (!(is_last && cfg_.pf_sparse_k > 0) && ensure_graph_pf(need_taps, gerr)) {
                            cudaGraphLaunch(graph_pf_[need_taps ? 1 : 0], s_);
                            used_graph = true;
                        }
                    } else if (ensure_graph_pf_seg(need_taps, gerr)) {
                        launch_prefill_tiered_graphed(chunk, need_taps, s_, pos_, is_last);
                        used_graph = true;
                    }
                }
                if (!used_graph) {
                    record_prefill_chunk(chunk, need_taps, s_, pos_, is_last);
                }

                if (is_last) {
                    // Only compute out_hc + LM Head for the FINAL token (T=1 -> 256x less LM Head work!)
                    cudaMemcpyAsync(d_R_, pf_R_ + (size_t)(chunk - 1) * HD, (size_t)HD * 4, cudaMemcpyDeviceToDevice, s_);
                    if (want_samp) {
                        run_last_samp_from_dR(0);
                    } else {
                        op_hc_norm_quant(d_R_, out_hc_.d_norm, d_xn_, act_hd_, 1, D, EPS, s_);
                        hc_down_silu_quant_v4_sm75(out_hc_.down_inj, act_hd_, nullptr, act_lr_, d_split_, d_bar_state_, 1, s_);
                        hc_up_mix_quant_sm75(out_hc_.up, act_lr_, d_xn_, d_mixed_, &act_d_, 1, D, HC, s_);
                        sm75_matmul_argmax(lm_head_, act_d_, d_arg_val_, d_arg_idx_, d_argmax_,
                                           d_draft_ids_, d_keep_, d_next_tok_, 1, false, s_, cfg_.core_lm_head, nullptr, nullptr);
                        cudaMemcpyAsync(h_meta_pin_ + 32, d_argmax_, 4, cudaMemcpyDeviceToHost, s_);
                    }
                    cudaStreamSynchronize(s_);
                    ev_used[0] = ev_used[1] = false;
                } else if (need_taps) {
                    cudaStreamSynchronize(s_);
                    ev_used[0] = ev_used[1] = false;
                }
                if (need_taps) {
                    int s0 = std::max(0, tap_start_tok - done);
                    for (int sub = s0; sub < chunk; sub += MAX_T) {
                        int nsub = std::min(MAX_T, chunk - sub);
                        on_chunk_taps(pf_taps_packed_ + (size_t)sub * (5 * D), nsub, pos_ + sub);
                    }
                }
                buf ^= 1;
            }
            for (int i = 0; i < chunk; ++i) {
                ple_ctx_[0] = ple_ctx_[1];
                ple_ctx_[1] = tokens[done + i];
            }
            pos_ += chunk;
            done += chunk;
        }
        if (tiered_kv_.is_ready()) {
            if (!tiered_lru_warmed_) {
                tiered_kv_.invalidate_lru();
            }
            tiered_flushed_blk_ = pos_ >> 6;
            tiered_last_page_   = -1;
            if (d_qsa_sparse_page_) {
                cudaMemsetAsync(d_qsa_sparse_page_, 0xFF, (size_t)N_QSA * QSA_NKV * sizeof(int32_t), s_);
            }
            cudaStreamSynchronize(s_);
            cudaStreamSynchronize(tiered_kv_.dma_stream());
            tiered_kv_.log_perf_stats("prefill");
            // v13: Pre-allocate upcoming 16K host chunk before decode so crossing a 256-blk boundary never stalls decode with 10x17MiB cudaHostAlloc (gt50=0!)
            tiered_kv_.prealloc_chunk_for_block(pos_ >> 6);
            tiered_kv_.prealloc_chunk_for_block((pos_ + 2048) >> 6);
        } else if (d_ptr_qsa_kmin_ != nullptr) {
            const int end_blk = pos_ >> 6;
            if (end_blk > prefill_blk_start) {
                op_qsa_update_k_envelope_range(d_ptr_qsa_k_, d_ptr_qsa_kmin_, d_ptr_qsa_kmax_,
                                               prefill_blk_start, end_blk - prefill_blk_start,
                                               N_QSA, cfg_.max_ctx, QSA_NKV, QSA_HD, cfg_.kv_qmode, s_);
            }
            cudaMemsetAsync(d_qsa_sparse_page_, 0xFF, (size_t)N_QSA * QSA_NKV * sizeof(int32_t), s_);
            cudaStreamSynchronize(s_);
        }
        if (imat_cal_active_) imat_cal_tokens_ += (uint64_t)n_tokens;
        if (want_samp) {
            std::memcpy(out_top128->ids,  h_samp_tids_pin_,  128 * sizeof(int32_t));
            std::memcpy(out_top128->vals, h_samp_tvals_pin_, 128 * sizeof(float));
            out_top128->row_max     = h_samp_stats_pin_[0];
            out_top128->Z_full      = h_samp_stats_pin_[1];
            out_top128->query_logit = h_samp_stats_pin_[2];
            next_token = out_top128->ids[0];
        } else {
            next_token = h_meta_pin_[32];
        }
        if (prefill_ms) *prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    while (done < n_tokens) {
        int chunk = std::min(MAX_T, n_tokens - done);
        bool is_last = (done + chunk == n_tokens);
        embed_ram_.gather(tokens + done, chunk, h_x0_pin_);
        if (!cfg_.ple_gguf.empty()) {
            ple_ram_.gather(tokens + done, chunk, ple_ctx_, h_ple_pin_);
        }
        h_meta_pin_[0] = pos_;
        cudaMemcpyAsync(d_pos0_, h_meta_pin_, 4, cudaMemcpyHostToDevice, s_);
        cudaMemcpyAsync(d_x0_, h_x0_pin_, (size_t)chunk * D * 4, cudaMemcpyHostToDevice, s_);
        if (!cfg_.ple_gguf.empty()) {
            cudaMemcpyAsync(d_ple_emb_, h_ple_pin_, (size_t)chunk * D * 4, cudaMemcpyHostToDevice, s_);
        }
        if (is_last && want_samp) {
            record_forward(chunk, true, false, false, s_, 0, /*allow_sparse=*/false, false, /*warm_lru=*/true);
            run_last_samp_from_dR(chunk - 1);
        } else {
            record_forward(chunk, true, is_last, false, s_, 0, /*allow_sparse=*/false, false, /*warm_lru=*/is_last);
            if (is_last) {
                cudaMemcpyAsync(h_meta_pin_ + 32, d_argmax_ + (chunk - 1), 4, cudaMemcpyDeviceToHost, s_);
            }
        }
        cudaStreamSynchronize(s_);
        if (on_chunk_taps && done + chunk > tap_start_tok) {
            int s0 = std::max(0, tap_start_tok - done);
            on_chunk_taps(d_taps_packed_ + (size_t)s0 * (5 * D), chunk - s0, pos_ + s0);
        }
        for (int i = 0; i < chunk; ++i) {
            ple_ctx_[0] = ple_ctx_[1];
            ple_ctx_[1] = tokens[done + i];
        }
        pos_ += chunk;
        done += chunk;
    }
    if (tiered_kv_.is_ready()) {
        if (!tiered_lru_warmed_) {
            tiered_kv_.invalidate_lru();
        }
        tiered_flushed_blk_ = pos_ >> 6;
        tiered_last_page_   = -1;
        if (d_qsa_sparse_page_) {
            cudaMemsetAsync(d_qsa_sparse_page_, 0xFF, (size_t)N_QSA * QSA_NKV * sizeof(int32_t), s_);
        }
        cudaStreamSynchronize(s_);
        cudaStreamSynchronize(tiered_kv_.dma_stream());
    } else if (d_ptr_qsa_kmin_ != nullptr) {
        const int end_blk = pos_ >> 6;
        if (end_blk > prefill_blk_start) {
            op_qsa_update_k_envelope_range(d_ptr_qsa_k_, d_ptr_qsa_kmin_, d_ptr_qsa_kmax_,
                                           prefill_blk_start, end_blk - prefill_blk_start,
                                           N_QSA, cfg_.max_ctx, QSA_NKV, QSA_HD, cfg_.kv_qmode, s_);
        }
        cudaMemsetAsync(d_qsa_sparse_page_, 0xFF, (size_t)N_QSA * QSA_NKV * sizeof(int32_t), s_);
        cudaStreamSynchronize(s_);
    }
    if (imat_cal_active_) imat_cal_tokens_ += (uint64_t)n_tokens;
    if (want_samp) {
        std::memcpy(out_top128->ids,  h_samp_tids_pin_,  128 * sizeof(int32_t));
        std::memcpy(out_top128->vals, h_samp_tvals_pin_, 128 * sizeof(float));
        out_top128->row_max     = h_samp_stats_pin_[0];
        out_top128->Z_full      = h_samp_stats_pin_[1];
        out_top128->query_logit = h_samp_stats_pin_[2];
        next_token = out_top128->ids[0];
    } else {
        next_token = h_meta_pin_[32];
        // v12 Phase 3C: Pre-capture decode & Tiered 11-seg graphs before returning from prefill -> 0 first-token / first-page capture spikes!
        if (cfg_.use_graphs && !imat_cal_active_) {
            std::string gerr;
            static constexpr int kTieredSyncPos = (TieredKvManager::kSinkBlks + TieredKvManager::kLocalRing) * 64 - 32;
            const bool need_seg = tiered_kv_.is_ready() && (pos_ >= kTieredSyncPos);
            if (on_chunk_taps == nullptr) {
                if (!graph_t1_) ensure_graph_t1(gerr);
                if (need_seg && !graph_t1_seg_tried_) ensure_graph_t1_seg(gerr);
            } else {
                if (!graph_ver_[8]) ensure_graph_spec(8, gerr);
                if (!graph_ver_[4]) ensure_graph_spec(4, gerr);
                if (need_seg && !graph_ver_seg_tried_[8]) ensure_graph_ver_seg(8, gerr);
                if (need_seg && !graph_ver_seg_tried_[4]) ensure_graph_ver_seg(4, gerr);
                if (need_seg && cfg_.cold_exp_ram_pct == 0 && !graph_ver_seg_tried_[16]) ensure_graph_ver_seg(16, gerr);
            }
        }
    }
    if (prefill_ms) *prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Qwen4Sm75Engine::step_t1(int32_t tok, int32_t& next_token, StepTiming* tm, float* d_tap_out) {
    (void)d_tap_out;
    CpuColdMoeEngine::StepGuard cpu_guard(cpu_moe_);
    auto t0 = std::chrono::steady_clock::now();
    std::string err;
    if (cfg_.use_graphs && !graph_t1_) {
        if (!ensure_graph_t1(err)) { std::fprintf(stderr, "Graph err: %s\n", err.c_str()); return false; }
    }

    // 1. CPU RAM gather (~1.5 us total for BOTH token_embd + 16 PLE rows!)
    embed_ram_.gather(&tok, 1, h_x0_pin_);
    if (!cfg_.ple_gguf.empty()) {
        ple_ram_.gather(&tok, 1, ple_ctx_, h_ple_pin_);
    }
    auto t1 = std::chrono::steady_clock::now();

    // 2. Async H2D (16 KB total -> ~1.5 us!) + Launch single captured CUDA Graph!
    if (commit_pending_) {
        cudaStreamWaitEvent(s_, ev_join_, 0);
        commit_pending_ = false;
    }
    h_meta_pin_[0] = pos_;
    cudaMemcpyAsync(d_pos0_, h_meta_pin_, 4, cudaMemcpyHostToDevice, s_);
    cudaMemcpyAsync(d_x0_, h_x0_pin_, D * 4, cudaMemcpyHostToDevice, s_);
    if (!cfg_.ple_gguf.empty()) {
        cudaMemcpyAsync(d_ple_emb_, h_ple_pin_, D * 4, cudaMemcpyHostToDevice, s_);
    }
    static constexpr int kTieredSyncPos = (TieredKvManager::kSinkBlks + TieredKvManager::kLocalRing) * 64 - 32;
    const bool need_tiered_res = tiered_kv_.is_ready() && (pos_ >= kTieredSyncPos) && ((pos_ >> 4) != tiered_last_page_);
    if (cfg_.use_graphs && !need_tiered_res) {
        cudaGraphLaunch(graph_t1_, s_);
    } else if (cfg_.use_graphs && need_tiered_res && ensure_graph_t1_seg(err)) {
        for (int seg = 0; seg <= N_QSA; ++seg) {
            cudaGraphLaunch(graph_t1_seg_[seg], s_);
            if (seg < N_QSA) {
                tiered_kv_.finish_gpu_try_resolve(
                    seg, pos_,
                    d_qsa_blk_list_    + (size_t)seg * QSA_NKV * 512,
                    d_qsa_n_blks_      + (size_t)seg * QSA_NKV,
                    d_qsa_slot_list_   + (size_t)seg * QSA_NKV * 512,
                    d_qsa_slot_n_blks_ + (size_t)seg * QSA_NKV, s_);
            }
        }
        tiered_last_page_ = pos_ >> 4;
    } else {
        record_forward(1, true, true, false, s_, 0, true, need_tiered_res);
        if (need_tiered_res) tiered_last_page_ = pos_ >> 4;
    }
    cudaMemcpyAsync(h_meta_pin_ + 32, d_argmax_, 4, cudaMemcpyDeviceToHost, s_);
    cudaStreamSynchronize(s_);
    auto t2 = std::chrono::steady_clock::now();

    next_token = h_meta_pin_[32];
    ple_ctx_[0] = ple_ctx_[1];
    ple_ctx_[1] = tok;
    pos_ += 1;
    if (tiered_kv_.is_ready() && (pos_ >> 6) > tiered_flushed_blk_) {
        tiered_kv_.flush_blocks_d2h(tiered_flushed_blk_, pos_ >> 6, s_);
        tiered_flushed_blk_ = pos_ >> 6;
    }

    if (tm) {
        tm->ple_cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        tm->gpu_ms     = std::chrono::duration<double, std::milli>(t2 - t1).count();
        tm->total_ms   = std::chrono::duration<double, std::milli>(t2 - t0).count();
    }
    return true;
}

bool Qwen4Sm75Engine::verify_window(const int32_t* draft_ids, int T, int& keep, int32_t& next_tok, StepTiming* tm) {
    int32_t parent[MAX_T], depth[MAX_T], win_path[MAX_T];
    uint32_t mask[MAX_T];
    for (int i = 0; i < T; ++i) {
        parent[i] = i - 1;
        depth[i]  = i;
        mask[i]   = (1u << (i + 1)) - 1u;
    }
    return verify_tree(draft_ids, parent, depth, mask, T, keep, next_tok, win_path, tm);
}

bool Qwen4Sm75Engine::verify_tree(const int32_t* draft_ids, const int32_t* parent, const int32_t* depth,
                                  const uint32_t* mask, int T, int& keep, int32_t& next_tok,
                                  int32_t* win_path_out, StepTiming* tm) {
    if (T < 2 || T > MAX_T) return false;
    CpuColdMoeEngine::StepGuard cpu_guard(cpu_moe_);
    std::string err;
    if (cfg_.use_graphs && !graph_ver_[T]) {
        if (!ensure_graph_spec(T, err)) { std::fprintf(stderr, "Graph err: %s\n", err.c_str()); return false; }
    }
    auto t0 = std::chrono::steady_clock::now();

    // 1. CPU RAM gather for all T tree nodes (~3-8 us!)
    embed_ram_.gather(draft_ids, T, h_x0_pin_);
    if (!cfg_.ple_gguf.empty()) {
        ple_ram_.gather_tree(draft_ids, parent, T, ple_ctx_, h_ple_pin_);
    }
    auto t1 = std::chrono::steady_clock::now();

    // 2. Async H2D + Verify Graph on s_ + ASYNC Commit Graph on s_sh_ (overlaps 100% with next round's DFlash2!)
    if (commit_pending_) {
        cudaStreamWaitEvent(s_, ev_join_, 0);
        commit_pending_ = false;
    }
    h_meta_pin_[0] = pos_;
    for (int i = 0; i < T; ++i) {
        h_meta_pin_[1 + i]  = draft_ids[i];
        h_meta_pin_[64 + i] = parent[i];
        h_meta_pin_[80 + i] = depth[i];
        reinterpret_cast<uint32_t*>(h_meta_pin_)[96 + i] = mask[i];
    }
    cudaMemcpyAsync(d_pos0_,        h_meta_pin_,      4,     cudaMemcpyHostToDevice, s_);
    cudaMemcpyAsync(d_draft_ids_,   h_meta_pin_ + 1,  T * 4, cudaMemcpyHostToDevice, s_);
    cudaMemcpyAsync(d_tree_parent_, h_meta_pin_ + 64, T * 4, cudaMemcpyHostToDevice, s_);
    cudaMemcpyAsync(d_tree_depth_,  h_meta_pin_ + 80, T * 4, cudaMemcpyHostToDevice, s_);
    cudaMemcpyAsync(d_tree_mask_,   h_meta_pin_ + 96, T * 4, cudaMemcpyHostToDevice, s_);
    cudaMemcpyAsync(d_x0_,          h_x0_pin_, (size_t)T * D * 4, cudaMemcpyHostToDevice, s_);
    if (!cfg_.ple_gguf.empty()) {
        cudaMemcpyAsync(d_ple_emb_, h_ple_pin_, (size_t)T * D * 4, cudaMemcpyHostToDevice, s_);
    }
    static constexpr int kTieredSyncPos = (TieredKvManager::kSinkBlks + TieredKvManager::kLocalRing) * 64 - 32;
    const bool need_tiered_res = tiered_kv_.is_ready() && (pos_ >= kTieredSyncPos) && ((pos_ >> 4) != tiered_last_page_);
    if (cfg_.use_graphs && !need_tiered_res) {
        cudaGraphLaunch(graph_ver_[T], s_);
    } else if (cfg_.use_graphs && need_tiered_res && ensure_graph_ver_seg(T, err)) {
        for (int seg = 0; seg <= N_QSA; ++seg) {
            cudaGraphLaunch(graph_ver_seg_[T][seg], s_);
            if (seg < N_QSA) {
                tiered_kv_.finish_gpu_try_resolve(
                    seg, pos_,
                    d_qsa_blk_list_    + (size_t)seg * QSA_NKV * 512,
                    d_qsa_n_blks_      + (size_t)seg * QSA_NKV,
                    d_qsa_slot_list_   + (size_t)seg * QSA_NKV * 512,
                    d_qsa_slot_n_blks_ + (size_t)seg * QSA_NKV, s_);
            }
        }
        tiered_last_page_ = pos_ >> 4;
    } else {
        record_forward(T, false, true, true, s_, 0, true, need_tiered_res);
        if (need_tiered_res) tiered_last_page_ = pos_ >> 4;
    }
    cudaMemcpyAsync(h_meta_pin_ + 32, d_keep_,     4,     cudaMemcpyDeviceToHost, s_);
    cudaMemcpyAsync(h_meta_pin_ + 33, d_next_tok_, 4,     cudaMemcpyDeviceToHost, s_);
    cudaMemcpyAsync(h_meta_pin_ + 34, d_win_path_, T * 4, cudaMemcpyDeviceToHost, s_);
    if (cfg_.commit_mode == 2) {
        // Serial Commit on s_ before returning (zero SM contention with next round's DFlash2!)
        if (cfg_.use_graphs && graph_com_) cudaGraphLaunch(graph_com_, s_);
        else record_commit(s_);
        commit_pending_ = false;
    } else {
        // Fork Commit Graph onto s_sh_ asynchronously — runs concurrently with CPU gather & next round's DFlash2!
        cudaEventRecord(ev_fork_, s_);
        cudaStreamWaitEvent(s_sh_, ev_fork_, 0);
        if (cfg_.use_graphs && graph_com_) {
            cudaGraphLaunch(graph_com_, s_sh_);
        } else {
            record_commit(s_sh_);
        }
        cudaEventRecord(ev_join_, s_sh_);
        commit_pending_ = true;
    }
    // Sync ONLY s_ (Verify + tiny D2H): Commit Graph is completely hidden behind DFlash2 (mode 0/1)!
    cudaStreamSynchronize(s_);
    auto t2 = std::chrono::steady_clock::now();

    keep     = h_meta_pin_[32];
    next_tok = h_meta_pin_[33];
    for (int i = 0; i < keep; ++i) {
        int32_t idx = h_meta_pin_[34 + i];
        if (win_path_out) win_path_out[i] = idx;
        ple_ctx_[0] = ple_ctx_[1];
        ple_ctx_[1] = draft_ids[idx];
    }
    pos_ += keep;
    if (tiered_kv_.is_ready() && (pos_ >> 6) > tiered_flushed_blk_) {
        flush_pending_commit();
        tiered_kv_.flush_blocks_d2h(tiered_flushed_blk_, pos_ >> 6, s_);
        tiered_flushed_blk_ = pos_ >> 6;
    }

    if (tm) {
        tm->ple_cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        tm->gpu_ms     = std::chrono::duration<double, std::milli>(t2 - t1).count();
        tm->total_ms   = std::chrono::duration<double, std::milli>(t2 - t0).count();
    }
    return true;
}

bool Qwen4Sm75Engine::profile_forward(const int32_t* tokens, int T) {
    flush_pending_commit();
    CpuColdMoeEngine::StepGuard cpu_guard(cpu_moe_);
    // TRUE CUDA-GRAPH DIFFERENTIAL ABLATION!
    // Measures the EXACT time of EVERY component INSIDE the REAL captured CUDA Graph (0 event-drain artifacts!)
    embed_ram_.gather(tokens, T, h_x0_pin_);
    if (!cfg_.ple_gguf.empty()) ple_ram_.gather(tokens, T, ple_ctx_, h_ple_pin_);
    h_meta_pin_[0] = pos_;
    cudaMemcpyAsync(d_pos0_, h_meta_pin_, 4, cudaMemcpyHostToDevice, s_);
    cudaMemcpyAsync(d_x0_, h_x0_pin_, (size_t)T * D * 4, cudaMemcpyHostToDevice, s_);
    if (!cfg_.ple_gguf.empty()) cudaMemcpyAsync(d_ple_emb_, h_ple_pin_, (size_t)T * D * 4, cudaMemcpyHostToDevice, s_);
    // Warm up router topk_ids & GPU boost clocks with 3 full passes first
    for (int w = 0; w < 3; ++w) record_forward(T, false, true, false, s_, 0);
    cudaStreamSynchronize(s_);

    auto measure_graph = [&](uint32_t mask, size_t& out_nodes) -> double {
        cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal);
        record_forward(T, false, true, false, s_, mask);
        cudaGraph_t g = nullptr;
        cudaStreamEndCapture(s_, &g);
        cudaGraphGetNodes(g, nullptr, &out_nodes);
        cudaGraphExec_t ge = nullptr;
        cudaGraphInstantiate(&ge, g, 0);
        cudaGraphDestroy(g);
        cudaGraphUpload(ge, s_);
        // 3 warmup + 10 timed replays!
        for (int i = 0; i < 3; ++i) cudaGraphLaunch(ge, s_);
        cudaStreamSynchronize(s_);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a, s_);
        for (int i = 0; i < 10; ++i) cudaGraphLaunch(ge, s_);
        cudaEventRecord(b, s_);
        cudaStreamSynchronize(s_);
        float ms = 0; cudaEventElapsedTime(&ms, a, b);
        cudaEventDestroy(a); cudaEventDestroy(b);
        cudaGraphExecDestroy(ge);
        return ms / 10.0;
    };

    size_t n_full = 0, nn = 0;
    double t_full = measure_graph(0, n_full);
    struct Item { const char* name; uint32_t bit; };
    const Item items[] = {
        {"HC (81x)       ", 1u},
        {"GDN proj (30x) ", 2u},
        {"GDN rec  (30x) ", 4u},
        {"QSA all  (10x) ", 8u},
        {"Router   (40x) ", 16u},
        {"SharedExp(40x) ", 32u},
        {"MoE GU+Sw+DN   ", 64u},
        {"Combine  (40x) ", 128u},
        {"LM Head + Arg  ", 256u},
    };
    std::fprintf(stderr, "\n=== [qwen4-sm75] TRUE CUDA-Graph Differential Ablation (T=%d, full=%.3f ms, %zu nodes) ===\n",
                 T, t_full, n_full);
    double sum_d = 0;
    for (auto& it : items) {
        double t_wo = measure_graph(it.bit, nn);
        double d = t_full - t_wo;
        sum_d += d;
        std::fprintf(stderr, "  %s : %6.3f ms  (-%3zu nodes)\n", it.name, d, n_full - nn);
    }
    std::fprintf(stderr, "  SUM OF DELTAS   : %6.3f ms  (full=%.3f ms, residual=%.3f ms)\n", sum_d, t_full, t_full - sum_d);
    // HC sub-stage breakdown (exact CUDA-Graph differential)
    const Item hc_items[] = {
        {"  hc_norm_q (41x)", 512u},
        {"  hc_down   (81x)", 1024u},
        {"  hc_up_mix (81x)", 2048u},
        {"  hc_inj_nq (40x)", 4096u},
    };
    for (auto& it : hc_items) {
        double t_wo = measure_graph(it.bit, nn);
        std::fprintf(stderr, "  %s : %6.3f ms  (-%3zu nodes)\n", it.name, t_full - t_wo, n_full - nn);
    }
    // Exact non-skipping GPU event breakdown (ZERO routing-collapse distortion!)
    {
        StageEvTimer stimer;
        stimer.init(640);
        constexpr int kRuns = 5;
        double acc[StageEvTimer::kNStages] = {};
        for (int r = 0; r < kRuns; ++r) {
            stimer.reset();
            record_forward(T, false, true, false, s_, 0, true, false, false, -1, &stimer);
            cudaStreamSynchronize(s_);
            double one[StageEvTimer::kNStages] = {};
            stimer.sum_ms(one);
            for (int k = 0; k < StageEvTimer::kNStages; ++k) acc[k] += one[k];
        }
        stimer.destroy();
        static const char* kNames[12] = {
            "PLE      ( 1x)", "HC+Norm  (81x)", "GDN proj (30x)", "GDN pre  (30x)",
            "GDN rec  (30x)", "QSA proj (10x)", "QSA attn (10x)", "Router   (40x)",
            "MoE+Sh GU(40x)", "MoE+Sh DN(40x)", "Combine  (40x)", "LM Head  ( 1x)"
        };
        double sum_ev = 0.0;
        std::fprintf(stderr, "  --- EXACT Non-Skipping Event Breakdown (T=%d, avg %d runs; Graph=%.3f ms) ---\n", T, kRuns, t_full);
        for (int k = 0; k < 12; ++k) {
            double v = acc[k] / kRuns;
            sum_ev += v;
            std::fprintf(stderr, "    %s : %6.3f ms\n", kNames[k], v);
        }
        std::fprintf(stderr, "    SUM OF EVENTS  : %6.3f ms (eager overhead vs Graph = %+.3f ms)\n", sum_ev, sum_ev - t_full);
    }
    return true;
}

bool Qwen4Sm75Engine::profile_prefill(int T, int sim_pos) {
    flush_pending_commit();
    CpuColdMoeEngine::StepGuard cpu_guard(cpu_moe_);
    CpuColdMoeEngine::PrefillGuard cpu_pf_guard(cpu_moe_);
    if (!ensure_prefill_slab()) return false;
    T = std::min(T, pf_cap_T_);
    std::vector<int32_t> toks(T);
    for (int i = 0; i < T; ++i) toks[i] = 1000 + (i * 97) % 30000;
    embed_ram_.gather(toks.data(), T, h_pf_x0_pin_[0]);
    if (!cfg_.ple_gguf.empty()) ple_ram_.gather(toks.data(), T, ple_ctx_, h_pf_ple_pin_[0]);
    h_meta_pin_[0] = std::min(sim_pos, std::max(0, cfg_.max_ctx - T));
    h_meta_pin_[1] = h_meta_pin_[0] + pf_sub_T_;
    h_meta_pin_[2] = h_meta_pin_[0] + 2 * pf_sub_T_;
    h_meta_pin_[3] = h_meta_pin_[0] + 3 * pf_sub_T_;
    cudaMemcpyAsync(d_pos0_, h_meta_pin_, 16, cudaMemcpyHostToDevice, s_);
    cudaMemcpyAsync(pf_x0_, h_pf_x0_pin_[0], (size_t)T * D * 4, cudaMemcpyHostToDevice, s_);
    if (!cfg_.ple_gguf.empty()) cudaMemcpyAsync(pf_ple_emb_, h_pf_ple_pin_[0], (size_t)T * D * 4, cudaMemcpyHostToDevice, s_);
    if (tiered_kv_.is_ready() && h_meta_pin_[0] > 0) {
        tiered_kv_.touch_chunks_for_profile(h_meta_pin_[0] >> 6);
    } else if (cfg_.pf_sparse_k > 0 && d_ptr_qsa_kmin_ != nullptr && h_meta_pin_[0] >= 64) {
        op_qsa_update_k_envelope_range(d_ptr_qsa_k_, d_ptr_qsa_kmin_, d_ptr_qsa_kmax_,
                                       0, h_meta_pin_[0] >> 6, N_QSA, cfg_.max_ctx,
                                       QSA_NKV, QSA_HD, cfg_.kv_qmode, s_);
    }
    // Warm up 2 full chunks + time true un-synced chunk wall time (using production Graph / 11-seg Tiered Graph!)
    auto run_pf_wall = [&]() {
        std::string gerr;
        if (T == pf_cap_T_ && cfg_.use_graphs && !imat_cal_active_) {
            if (!tiered_kv_.is_ready() && ensure_graph_pf(false, gerr)) {
                cudaGraphLaunch(graph_pf_[0], s_);
                return;
            }
            if (tiered_kv_.is_ready() && ensure_graph_pf_seg(false, gerr)) {
                launch_prefill_tiered_graphed(T, false, s_, h_meta_pin_[0], false);
                return;
            }
        }
        record_prefill_chunk(T, false, s_, h_meta_pin_[0]);
    };
    for (int w = 0; w < 2; ++w) run_pf_wall();
    cudaStreamSynchronize(s_);
    auto tw0 = std::chrono::steady_clock::now();
    run_pf_wall();
    cudaStreamSynchronize(s_);
    double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
    std::fprintf(stderr, "[qwen4-sm75] Un-synced full chunk wall time (T=%d, pos=%d): %.2f ms = %.1f tok/s\n",
                 T, h_meta_pin_[0], wall_ms, T * 1000.0 / std::max(wall_ms, 1e-3));

    cudaEvent_t ea, eb;
    cudaEventCreate(&ea); cudaEventCreate(&eb);
    auto timed = [&](double& acc, auto fn) {
        cudaEventRecord(ea, s_);
        fn();
        cudaEventRecord(eb, s_);
        cudaEventSynchronize(eb);
        float ms = 0.0f; cudaEventElapsedTime(&ms, ea, eb);
        acc += ms;
    };

    double t_ple = 0, t_hc = 0, t_gdn_proj = 0, t_gdn_pre = 0, t_gdn_rec = 0, t_qsa_proj = 0, t_qsa_attn = 0;
    double t_router = 0, t_shexp = 0, t_moe_gu = 0, t_moe_dn = 0, t_comb = 0;
    double t_hc_inj = 0, t_hc_down = 0, t_hc_up = 0, t_gdn_qkvz = 0, t_gdn_out = 0;
    double t_wy_sub[3] = {0.0, 0.0, 0.0};

    auto slice_qa = [](const QuantAct& qa, int t0, int tc) -> QuantAct {
        QuantAct s = qa;
        s.max_T = tc;
        s.q_dp  = qa.q_dp + (size_t)t0 * qa.max_K;
        s.q_tc  = qa.q_tc ? (qa.q_tc + (size_t)(t0 >> 3) * (qa.max_K >> 4) * 32) : nullptr;
        s.ds    = qa.ds   + (size_t)t0 * (qa.max_K >> 5);
        s.q_s16 = qa.q_s16 ? (qa.q_s16 + (size_t)t0 * (qa.max_K >> 5)) : nullptr;
        return s;
    };

    const int pf_past_blks = h_meta_pin_[0] >> 6;
    const int pf_tail_b1   = (h_meta_pin_[0] + T - 1) >> 6;
    const bool pf_track1_stream = tiered_kv_.is_ready() && (pf_past_blks > 0) &&
                                  (pf_tail_b1 >= TieredKvManager::kSinkBlks + TieredKvManager::kLocalRing) &&
                                  !(cfg_.pf_sparse_k > 0 && pf_past_blks > cfg_.pf_sparse_k + 34);
    const int pf_n_batches = (pf_past_blks + 255) >> 8;
    const int pf_prestage  = pf_track1_stream ? std::min(2, pf_n_batches) : 0;

    bool hc_norm_done = true;
    timed(t_hc_inj, [&]() { op_embed_broadcast_norm_quant_f16xn(pf_x0_, pf_R_, layers_[0].hc_attn.d_norm, pf_xn_h_, pf_act_hd_, T, D, EPS, s_); });
    for (int l = 0; l < L; ++l) {
        const LayerWeights& lw = layers_[l];
        if (pf_prestage > 0 && (l & 3) == 0) {
            const int qi_next = l >> 2;
            constexpr int kBatch = 256;
            tiered_kv_.stage_prefill_batch_h2d(qi_next, 0, std::min(kBatch, pf_past_blks),
                                               TieredKvManager::kDistStart, 0);
            tiered_kv_.record_dma_event(0);
            if (pf_prestage >= 2) {
                tiered_kv_.stage_prefill_batch_h2d(qi_next, kBatch, std::min(kBatch, pf_past_blks - kBatch),
                                                   TieredKvManager::kDistStart + kBatch, 1);
                tiered_kv_.record_dma_event(1);
            }
        }
        if (l == 1 && !cfg_.ple_gguf.empty()) {
            timed(t_ple, [&]() {
                const int ple_sub = std::min(pf_sub_T_, 408);
                for (int t0 = 0; t0 < T; t0 += ple_sub) {
                    const int tc = std::min(ple_sub, T - t0);
                    sm75_prefill_matmul(ple_w_.kv_proj, pf_act_d_, pf_ple_emb_ + (size_t)t0 * D, pf_ple_kv_, tc, s_);
                    op_ple_postops(pf_ple_kv_, pf_R_ + (size_t)t0 * HD, ple_w_.d_norm_key, ple_w_.d_norm_query, ple_w_.d_norm_conv,
                                   ple_w_.d_conv_w, d_ple_hist_, pf_ple_gated_, pf_ple_normg_, tc, D, HC, EPS, true, s_);
                }
            });
            hc_norm_done = false;
        }
        if (!hc_norm_done) timed(t_hc_inj, [&]() { op_hc_norm_quant_f16xn(pf_R_, lw.hc_attn.d_norm, pf_xn_h_, pf_act_hd_, T, D, EPS, s_); });
        timed(t_hc_down, [&]() { hc_down_silu_quant_prefill_imma_sm75(lw.hc_attn.down_inj, pf_act_hd_, pf_inj_, pf_act_lr_, T, s_); });
        timed(t_hc_up, [&]() {
            const Sm75Format attn_fmt = lw.is_qsa ? lw.qsa_qkv.fmt : lw.gdn_qkvz.fmt;
            if (T >= 17 && attn_fmt != Sm75Format::Q8 && attn_fmt != Sm75Format::Q4_0) {
                hc_up_mix_sb256_prefill_f16xn_sm75(lw.hc_attn.up, pf_act_lr_, pf_xn_h_, !lw.is_qsa ? pf_mixed_ : nullptr, pf_act_d_, T, D, HC, s_, false);
            } else {
                pf_act_d_.is_sb256 = false;
                hc_up_mix_quant_prefill_f16xn_sm75(lw.hc_attn.up, pf_act_lr_, pf_xn_h_, pf_mixed_, &pf_act_d_, T, D, HC, s_);
            }
        });
        hc_norm_done = false;
        if (!lw.is_qsa) {
            int gi = lw.gdn_idx;
            const float* ab_pre = nullptr;
            if (T >= 32) {
                timed(t_gdn_pre, [&]() { sm75_prefill_matmul(lw.gdn_ab, pf_act_d_, pf_mixed_, pf_gdn_ab_, T, s_); });
                ab_pre = pf_gdn_ab_;
            }
            for (int t0 = 0; t0 < T; t0 += pf_sub_T_) {
                const int tc = std::min(pf_sub_T_, T - t0);
                QuantAct sub_d  = slice_qa(pf_act_d_,  t0, tc);
                QuantAct sub_hd = slice_qa(pf_act_hd_, t0, tc);
                timed(t_gdn_qkvz, [&]() { sm75_prefill_matmul(lw.gdn_qkvz, sub_d, nullptr, pf_gdn_qkvz_, tc, s_); });
                timed(t_gdn_pre,  [&]() { op_gdn_preprocess(pf_gdn_qkvz_, (const half*)lw.gdn_ab.d_qs, pf_mixed_ + (size_t)t0 * D, lw.d_conv_w, lw.d_dt_bias, lw.d_ssm_a, d_gdn_convs_[gi], pf_gdn_qkv_, pf_gdn_gate_, pf_gdn_beta_, tc, D, GDN_HK, GDN_HV, GDN_S, EPS, true, s_, nullptr, ab_pre ? (ab_pre + (size_t)t0 * (2 * GDN_HV)) : nullptr); });
                if (cfg_.wy_gdn && tc >= 32) {
                    pf_act_4096_.is_sb256 = (lw.gdn_out.fmt != Sm75Format::Q8 && lw.gdn_out.fmt != Sm75Format::Q4_0);
                    op_gdn_wy_prefill_norm_quant(d_gdn_states_[gi], pf_gdn_qkv_, pf_gdn_qkvz_, pf_gdn_gate_, pf_gdn_beta_, lw.d_ssm_norm, pf_gdn_y_, pf_act_4096_, pf_wy_, pf_gdn_ss_, d_bar_state_ + 16, tc, GDN_HK, GDN_HV, GDN_S, EPS, s_, cfg_.gdn_fp16, t_wy_sub);
                } else {
                    pf_act_4096_.is_sb256 = false;
                    timed(t_gdn_rec, [&]() {
                        op_gdn_step_norm_quant(d_gdn_states_[gi], pf_gdn_qkv_, pf_gdn_qkvz_, pf_gdn_gate_, pf_gdn_beta_, lw.d_ssm_norm, pf_gdn_y_, pf_act_4096_, pf_gdn_ss_, d_bar_state_ + 16, tc, GDN_HK, GDN_HV, GDN_S, EPS, true, s_, cfg_.gdn_fp16);
                    });
                }
                timed(t_gdn_out, [&]() { sm75_prefill_matmul(lw.gdn_out, pf_act_4096_, nullptr, pf_block_out_, tc, s_); });
                timed(t_hc_inj,  [&]() { op_hc_inject_norm_quant_f16xn(pf_R_ + (size_t)t0 * HD, pf_block_out_, pf_inj_ + (size_t)t0 * HC, lw.hc_ffn.d_norm, pf_xn_h_ + (size_t)t0 * HD, sub_hd, tc, D, HC, 1, EPS, s_); });
            }
            hc_norm_done = true;
        } else {
            int qi = lw.qsa_idx;
            pf_qsa_act_4096_.is_sb256 = (T >= 17 && lw.qsa_out.fmt != Sm75Format::Q8 && lw.qsa_out.fmt != Sm75Format::Q4_0);
            timed(t_qsa_proj, [&]() { sm75_prefill_matmul(lw.qsa_qkv, pf_act_d_, nullptr, pf_qsa_qkv_, T, s_); });
            timed(t_qsa_attn, [&]() {
                if (tiered_kv_.is_ready()) tiered_kv_.wait_flush_done_on_compute(s_);
                op_qsa_norm_rope_kv_append(pf_qsa_qkv_, lw.d_q_norm, lw.d_k_norm, pf_qsa_qrot_, d_qsa_k_[qi], d_qsa_v_[qi], d_pos0_, T, kv_cap_toks(), QSA_NH, QSA_NKV, QSA_HD, QSA_ROT, ROPE_THETA, EPS, s_, nullptr, cfg_.kv_qmode, tiered_ring());
                if (tiered_kv_.is_ready()) {
                    run_qsa_prefill_tiered(qi, h_meta_pin_[0], T, pf_qsa_qrot_, pf_qsa_qkv_, d_pos0_, pf_qsa_scr_, pf_qsa_out_, pf_qsa_act_4096_, s_, false, pf_prestage);
                } else if (cfg_.pf_sparse_k > 0 && cfg_.kv_qmode == 1 && (T % 24 == 0) && d_qsa_kmin_[qi] != nullptr) {
                    int32_t* bl_qi = d_qsa_blk_list_ + (size_t)qi * QSA_NKV * 512;
                    int32_t* nb_qi = d_qsa_n_blks_   + (size_t)qi * QSA_NKV;
                    op_qsa_update_k_envelope_chunk(d_qsa_k_[qi], d_qsa_kmin_[qi], d_qsa_kmax_[qi],
                                                   d_pos0_, T, kv_cap_toks(), QSA_NKV, QSA_HD, cfg_.kv_qmode, s_, tiered_ring());
                    op_qsa_sparse_select_multi_q(pf_qsa_qrot_, T, d_qsa_kmin_[qi], d_qsa_kmax_[qi], d_pos0_,
                                                 d_qsa_sparse_scores_, bl_qi, nb_qi,
                                                 cfg_.pf_sparse_k, QSA_NH, QSA_NKV, QSA_HD, s_,
                                                 std::max(cfg_.pf_sparse_k, 320), true, cfg_.max_ctx);
                    op_qsa_prefill_attn_gate_quant(pf_qsa_qrot_, pf_qsa_qkv_, d_qsa_k_[qi], d_qsa_v_[qi], d_pos0_, T, kv_cap_toks(), QSA_NH, QSA_NKV, QSA_HD, pf_qsa_scr_, pf_qsa_out_, pf_qsa_act_4096_, s_, cfg_.kv_qmode, bl_qi, nb_qi);
                } else {
                    op_qsa_prefill_attn_gate_quant(pf_qsa_qrot_, pf_qsa_qkv_, d_qsa_k_[qi], d_qsa_v_[qi], d_pos0_, T, kv_cap_toks(), QSA_NH, QSA_NKV, QSA_HD, pf_qsa_scr_, pf_qsa_out_, pf_qsa_act_4096_, s_, cfg_.kv_qmode);
                }
            });
            timed(t_qsa_proj, [&]() { sm75_prefill_matmul(lw.qsa_out, pf_qsa_act_4096_, nullptr, pf_qsa_block_out_, T, s_); });
            timed(t_hc_inj,   [&]() { op_hc_inject_norm_quant_f16xn(pf_R_, pf_qsa_block_out_, pf_inj_, lw.hc_ffn.d_norm, pf_xn_h_, pf_act_hd_, T, D, HC, 1, EPS, s_); });
            hc_norm_done = true;
        }
        timed(t_hc_down, [&]() { hc_down_silu_quant_prefill_imma_sm75(lw.hc_ffn.down_inj, pf_act_hd_, pf_inj_, pf_act_lr_, T, s_); });
        timed(t_hc_up,   [&]() {
            if (T >= 128) {
                hc_up_mix_sb256_prefill_f16xn_sm75(lw.hc_ffn.up, pf_act_lr_, pf_xn_h_, pf_mixed_, pf_act_d_, T, D, HC, s_, lw.fwht_gu);
            } else {
                pf_act_d_.is_sb256 = false;
                hc_up_mix_quant_prefill_f16xn_sm75(lw.hc_ffn.up, pf_act_lr_, pf_xn_h_, pf_mixed_, &pf_act_d_, T, D, HC, s_, lw.fwht_gu);
            }
        });
        const int active_k = cfg_.layer_topk(l);
        timed(t_router, [&]() {
            router_topk_prefill_sm75(lw.router_sh, pf_mixed_, pf_rlogits_, pf_topk_ids_, pf_topk_w_, pf_sh_gate_, pf_moe_plan_, T, N_EXP, active_k, s_, cfg_.moe_drop_w);
            if (cpu_moe_.ready()) {
                moe_cpu_kick_grouped(pf_moe_plan_, d_exp_is_cold_ + (size_t)l * N_EXP, pf_act_d_,
                                     d_cpu_mb_, d_cpu_sync_, l, T, D, s_);
            }
        });
        timed(t_shexp,  [&]() {
            sm75_prefill_matmul(lw.shexp_gu, pf_act_d_, nullptr, pf_sh_gu_, T, s_);
            op_shexp_swiglu_quant(pf_sh_gu_, pf_act_512_, T, I_MOE, 1, s_);
            sm75_prefill_matmul(lw.shexp_dn, pf_act_512_, nullptr, pf_sh_y_, T, s_);
        });
        const int mg = std::min(T * active_k, N_EXP);
        timed(t_moe_gu, [&]() { moe_grouped_gu_swiglu_quant_prefill(lw.d_exp_gu_slab, lw.exp_gu_stride, pf_act_d_, pf_moe_plan_, T, mg, I_MOE, D, s_, lw.exp_gu_fmt, lw.d_exp_gu_off, lw.d_exp_gu_fmt, lw.fwht_dn); });
        timed(t_moe_dn, [&]() {
            moe_grouped_dn_prefill(lw.d_exp_dn_slab, lw.exp_dn_stride, pf_moe_plan_, T, mg, I_MOE, D, s_, active_k, lw.exp_dn_fmt, lw.d_exp_dn_off, lw.d_exp_dn_fmt);
            if (cpu_moe_.ready()) {
                moe_cpu_wait_scatter(pf_moe_plan_, d_cpu_mb_, d_cpu_sync_, active_k, D, s_);
            }
        });
        const bool fuse_next_norm = (l + 1 < L) && !(l == 0 && !cfg_.ple_gguf.empty());
        if (fuse_next_norm) {
            timed(t_comb, [&]() {
                if (pf_moe_plan_.dn_out_h) {
                    op_moe_combine_inject_norm_quant_f16xn_f16dn(pf_R_, pf_moe_plan_.dn_out_h, pf_topk_w_, pf_sh_y_, pf_sh_gate_, pf_inj_, layers_[l + 1].hc_attn.d_norm, pf_xn_h_, pf_act_hd_, T, D, HC, active_k, 1, EPS, s_);
                } else {
                    op_moe_combine_inject_norm_quant_f16xn(pf_R_, pf_moe_plan_.dn_out, pf_topk_w_, pf_sh_y_, pf_sh_gate_, pf_inj_, layers_[l + 1].hc_attn.d_norm, pf_xn_h_, pf_act_hd_, T, D, HC, active_k, 1, EPS, s_);
                }
            });
            hc_norm_done = true;
        } else {
            timed(t_comb, [&]() {
                if (pf_moe_plan_.dn_out_h) {
                    op_moe_combine_inject_f16dn(pf_R_, pf_moe_plan_.dn_out_h, pf_topk_w_, pf_sh_y_, pf_sh_gate_, pf_inj_, T, D, HC, active_k, 1, s_);
                } else {
                    op_moe_combine_inject(pf_R_, pf_moe_plan_.dn_out, pf_topk_w_, pf_sh_y_, pf_sh_gate_, pf_inj_, T, D, HC, active_k, 1, s_, nullptr);
                }
            });
            hc_norm_done = false;
        }
    }
    cudaEventDestroy(ea); cudaEventDestroy(eb);
    t_hc       += t_hc_inj + t_hc_down + t_hc_up;
    t_gdn_proj += t_gdn_qkvz + t_gdn_out;
    t_gdn_rec  += t_wy_sub[0] + t_wy_sub[1] + t_wy_sub[2];
    double tot = t_ple + t_hc + t_gdn_proj + t_gdn_pre + t_gdn_rec + t_qsa_proj + t_qsa_attn + t_router + t_shexp + t_moe_gu + t_moe_dn + t_comb;
    std::fprintf(stderr, "\n=== [qwen4-sm75] Prefill Stage Breakdown (T=%d, pos=%d, total=%.2f ms = %.1f tok/s) ===\n",
                 T, h_meta_pin_[0], tot, T * 1000.0 / std::max(tot, 1e-3));
    std::fprintf(stderr, "  PLE      (1x) : %6.2f ms\n  HC      (80x) : %6.2f ms  (inj=%.2f down=%.2f up=%.2f)\n  GDN_proj(30x) : %6.2f ms  (qkvz=%.2f out=%.2f)\n  GDN_pre (30x) : %6.2f ms\n  GDN_rec (30x) : %6.2f ms  (prep=%.2f state=%.2f normq=%.2f)\n  QSA_proj(10x) : %6.2f ms\n  QSA_attn(10x) : %6.2f ms\n  Router  (40x) : %6.2f ms\n  SharedEx(40x) : %6.2f ms\n  MoE_GU  (40x) : %6.2f ms\n  MoE_DN  (40x) : %6.2f ms\n  Combine (40x) : %6.2f ms\n",
                 t_ple, t_hc, t_hc_inj, t_hc_down, t_hc_up, t_gdn_proj, t_gdn_qkvz, t_gdn_out, t_gdn_pre, t_gdn_rec, t_wy_sub[0], t_wy_sub[1], t_wy_sub[2], t_qsa_proj, t_qsa_attn, t_router, t_shexp, t_moe_gu, t_moe_dn, t_comb);

    // Also micro-profile 10-layer QSA verify latency across T = 1, 2, 4, 8, 16 at this sim_pos!
    if (h_meta_pin_[0] >= 1024 && !tiered_kv_.is_ready()) {
        if (d_ptr_qsa_kmin_ != nullptr) {
            const int end_blk = h_meta_pin_[0] >> 6;
            op_qsa_update_k_envelope_range(d_ptr_qsa_k_, d_ptr_qsa_kmin_, d_ptr_qsa_kmax_,
                                           0, end_blk, N_QSA, cfg_.max_ctx, QSA_NKV, QSA_HD, cfg_.kv_qmode, s_);
            cudaEvent_t sa, sb; cudaEventCreate(&sa); cudaEventCreate(&sb);
            cudaMemsetAsync(d_qsa_sparse_page_, 0xFF, (size_t)N_QSA * QSA_NKV * sizeof(int32_t), s_);
            cudaEventRecord(sa, s_);
            for (int qi = 0; qi < N_QSA; ++qi) {
                op_qsa_sparse_select(d_qsa_qrot_, d_qsa_kmin_[qi], d_qsa_kmax_[qi], d_pos0_,
                                     d_qsa_sparse_page_ + qi * QSA_NKV,
                                     d_qsa_sparse_scores_,
                                     d_qsa_blk_list_ + qi * QSA_NKV * 512,
                                     d_qsa_n_blks_ + qi * QSA_NKV,
                                     cfg_.qsa_sparse_k, QSA_NH, QSA_NKV, QSA_HD, s_,
                                     cfg_.qsa_sparse_max, cfg_.qsa_sparse_adapt, cfg_.max_ctx);
            }
            cudaEventRecord(sb, s_);
            cudaEventSynchronize(sb);
            float ms_sel = 0.0f; cudaEventElapsedTime(&ms_sel, sa, sb);
            cudaEventDestroy(sa); cudaEventDestroy(sb);
            std::fprintf(stderr, "  QSA_select(10x,68SM) @ pos=%d : %.2f ms\n", h_meta_pin_[0], ms_sel);
        }
        cudaEvent_t va, vb; cudaEventCreate(&va); cudaEventCreate(&vb);
        std::fprintf(stderr, "  QSA_verify(10x%s) @ pos=%d :", d_qsa_blk_list_ ? ",SPARSE" : "", h_meta_pin_[0]);
        for (int tv : {1, 2, 4, 8, 16}) {
            auto run_10 = [&]() {
                for (int qi = 0; qi < N_QSA; ++qi) {
                    const int32_t* bl = d_qsa_blk_list_ ? (d_qsa_blk_list_ + qi * QSA_NKV * 512) : nullptr;
                    const int32_t* nb = d_qsa_n_blks_   ? (d_qsa_n_blks_   + qi * QSA_NKV)       : nullptr;
                    op_qsa_attn_gate_quant(d_qsa_qrot_, d_qsa_qkv_, d_qsa_k_[qi], d_qsa_v_[qi], d_pos0_, tv, cfg_.max_ctx, QSA_NH, QSA_NKV, QSA_HD, d_qsa_scr_, d_qsa_out_, act_4096_, s_, nullptr, nullptr, cfg_.kv_qmode, bl, nb);
                }
            };
            for (int r = 0; r < 2; ++r) run_10();
            cudaStreamSynchronize(s_);
            cudaEventRecord(va, s_);
            for (int r = 0; r < 5; ++r) run_10();
            cudaEventRecord(vb, s_);
            cudaEventSynchronize(vb);
            float ms = 0.0f; cudaEventElapsedTime(&ms, va, vb);
            std::fprintf(stderr, "  T=%d:%.2fms", tv, ms / 5.0f);
        }
        std::fprintf(stderr, "\n");
        cudaEventDestroy(va); cudaEventDestroy(vb);
    }
    return true;
}

void Qwen4Sm75Engine::diag_gdn_moe_stats(const int32_t* tokens, int T) {
    flush_pending_commit();
    // 1. Inspect GDN state dynamic range across all 30 GDN layers!
    const size_t n_per = (size_t)GDN_S * GDN_HV * GDN_S;
    std::vector<float> h_st(n_per);
    std::vector<half> h_sth(cfg_.gdn_fp16 ? n_per : 0);
    double g_max = 0, g_sum2 = 0; size_t g_tot = 0, g_sub = 0, g_ovf = 0, g_gt10 = 0;
    for (int i = 0; i < N_GDN; ++i) {
        if (cfg_.gdn_fp16) {
            cudaMemcpy(h_sth.data(), d_gdn_states_[i], n_per * sizeof(half), cudaMemcpyDeviceToHost);
            for (size_t k = 0; k < n_per; ++k) h_st[k] = __half2float(h_sth[k]) * 0.0625f;
        } else {
            cudaMemcpy(h_st.data(), d_gdn_states_[i], n_per * 4, cudaMemcpyDeviceToHost);
        }
        double lmax = 0, lsum2 = 0;
        for (float v : h_st) {
            double a = std::fabs((double)v);
            if (a > lmax) lmax = a;
            lsum2 += a * a;
            if (a > 0.0 && a < 6.1035e-5) ++g_sub;
            if (a > 65504.0) ++g_ovf;
            if (a > 10.0) ++g_gt10;
        }
        if (lmax > g_max) g_max = lmax;
        g_sum2 += lsum2; g_tot += n_per;
    }
    std::fprintf(stderr, "\n=== [diag] GDN State Range (30 layers, pos=%d) ===\n", pos_);
    std::fprintf(stderr, "  absmax=%.4f | rms=%.5f | >10: %zu (%.3f%%) | >65504(FP16 ovf): %zu | FP16 subnorm(<6e-5): %.2f%%\n",
                 g_max, std::sqrt(g_sum2 / std::max<size_t>(1, g_tot)), g_gt10, 100.0 * g_gt10 / g_tot, g_ovf, 100.0 * g_sub / g_tot);

    // 2. Inspect MoE router topk_w[0..7] and T=8 unique/singleton expert statistics across all 40 layers!
    embed_ram_.gather(tokens, T, h_x0_pin_);
    if (!cfg_.ple_gguf.empty()) ple_ram_.gather(tokens, T, ple_ctx_, h_ple_pin_);
    h_meta_pin_[0] = pos_;
    cudaMemcpyAsync(d_pos0_, h_meta_pin_, 4, cudaMemcpyHostToDevice, s_);
    cudaMemcpyAsync(d_x0_, h_x0_pin_, (size_t)T * D * 4, cudaMemcpyHostToDevice, s_);
    if (!cfg_.ple_gguf.empty()) cudaMemcpyAsync(d_ple_emb_, h_ple_pin_, (size_t)T * D * 4, cudaMemcpyHostToDevice, s_);

    double rank_w[8] = {};
    double tot_uniq = 0, tot_sing = 0, sing_lt[4] = {};
    const float ths[4] = {0.04f, 0.06f, 0.08f, 0.10f};
    std::vector<float> h_w(T * TOP_K);
    std::vector<int32_t> h_id(T * TOP_K);

    // Step layer by layer capturing router weights!
    bool hc_norm_done = true;
    op_embed_broadcast_norm_quant(d_x0_, d_R_, layers_[0].hc_attn.d_norm, d_xn_, act_hd_, T, D, EPS, s_);
    for (int l = 0; l < L; ++l) {
        const LayerWeights& lw = layers_[l];
        if (l == 1 && !cfg_.ple_gguf.empty()) {
            sm75_matmul(ple_w_.kv_proj, act_d_, d_ple_emb_, d_ple_kv_, T, d_split_, s_);
            op_ple_postops(d_ple_kv_, d_R_, ple_w_.d_norm_key, ple_w_.d_norm_query, ple_w_.d_norm_conv,
                           ple_w_.d_conv_w, d_ple_hist_, d_ple_gated_, d_ple_normg_, T, D, HC, EPS, false, s_);
            hc_norm_done = false;
        }
        if (!hc_norm_done) op_hc_norm_quant(d_R_, lw.hc_attn.d_norm, d_xn_, act_hd_, T, D, EPS, s_);
        hc_norm_done = false;
        int sk = sm75_matmul_splitk(lw.hc_attn.down_inj, act_hd_, nullptr, d_down_inj_, T, d_split_, s_);
        op_hc_down_silu_quant((sk > 1) ? d_split_ : d_down_inj_, d_inj_, true, act_lr_, T, LR, HC, sk, s_);
        hc_up_mix_quant_sm75(lw.hc_attn.up, act_lr_, d_xn_, d_mixed_, &act_d_, T, D, HC, s_);
        if (!lw.is_qsa) {
            int gi = lw.gdn_idx;
            sm75_matmul(lw.gdn_qkvz, act_d_, nullptr, d_gdn_qkvz_sav_[gi], T, d_split_, s_);
            op_gdn_preprocess(d_gdn_qkvz_sav_[gi], (const half*)lw.gdn_ab.d_qs, d_mixed_, lw.d_conv_w, lw.d_dt_bias, lw.d_ssm_a,
                              d_gdn_convs_[gi], d_gdn_qkv_sav_[gi], d_gdn_gate_sav_[gi], d_gdn_beta_sav_[gi],
                              T, D, GDN_HK, GDN_HV, GDN_S, EPS, false, s_);
            op_gdn_step_norm_quant(d_gdn_states_[gi], d_gdn_qkv_sav_[gi], d_gdn_qkvz_sav_[gi], d_gdn_gate_sav_[gi], d_gdn_beta_sav_[gi],
                                   lw.d_ssm_norm, d_gdn_y_, act_4096_, d_gdn_ss_, d_bar_state_ + 16,
                                   T, GDN_HK, GDN_HV, GDN_S, EPS, false, s_, cfg_.gdn_fp16);
            int osk = sm75_matmul_splitk(lw.gdn_out, act_4096_, nullptr, d_block_out_, T, d_split_, s_);
            op_hc_inject_norm_quant(d_R_, (osk > 1) ? d_split_ : d_block_out_, d_inj_, lw.hc_ffn.d_norm, d_xn_, act_hd_, T, D, HC, osk, EPS, s_);
        } else {
            int qi = lw.qsa_idx;
            sm75_matmul(lw.qsa_qkv, act_d_, nullptr, d_qsa_qkv_, T, d_split_, s_);
            op_qsa_norm_rope_kv_append(d_qsa_qkv_, lw.d_q_norm, lw.d_k_norm, d_qsa_qrot_, d_qsa_k_[qi], d_qsa_v_[qi], d_pos0_, T, cfg_.max_ctx, QSA_NH, QSA_NKV, QSA_HD, QSA_ROT, ROPE_THETA, EPS, s_, nullptr, cfg_.kv_qmode);
            op_qsa_attn_gate_quant(d_qsa_qrot_, d_qsa_qkv_, d_qsa_k_[qi], d_qsa_v_[qi], d_pos0_, T, cfg_.max_ctx, QSA_NH, QSA_NKV, QSA_HD, d_qsa_scr_, d_qsa_out_, act_4096_, s_, nullptr, nullptr, cfg_.kv_qmode);
            int osk = sm75_matmul_splitk(lw.qsa_out, act_4096_, nullptr, d_block_out_, T, d_split_, s_);
            op_hc_inject_norm_quant(d_R_, (osk > 1) ? d_split_ : d_block_out_, d_inj_, lw.hc_ffn.d_norm, d_xn_, act_hd_, T, D, HC, osk, EPS, s_);
        }
        sk = sm75_matmul_splitk(lw.hc_ffn.down_inj, act_hd_, nullptr, d_down_inj_, T, d_split_, s_);
        op_hc_down_silu_quant((sk > 1) ? d_split_ : d_down_inj_, d_inj_, true, act_lr_, T, LR, HC, sk, s_);
        hc_up_mix_quant_sm75(lw.hc_ffn.up, act_lr_, d_xn_, d_mixed_, &act_d_, T, D, HC, s_);
        const int active_k = cfg_.layer_topk(l);
        router_topk_fused_sm75(lw.router_sh, d_mixed_, d_rlogits_, d_topk_ids_, d_topk_w_, d_sh_gate_, moe_plan_, d_bar_state_ + 9, T, N_EXP, active_k, s_, cfg_.moe_drop_w, nullptr, nullptr, nullptr, nullptr, 0, 0, d_split_);
        cudaMemcpyAsync(h_id.data(), d_topk_ids_, T * active_k * 4, cudaMemcpyDeviceToHost, s_);
        cudaMemcpyAsync(h_w.data(), d_topk_w_, T * active_k * 4, cudaMemcpyDeviceToHost, s_);
        int sh_gu_sk = sm75_matmul_splitk(lw.shexp_gu, act_d_, nullptr, d_sh_gu_, T, d_split_, s_);
        op_shexp_swiglu_quant((sh_gu_sk > 1) ? d_split_ : d_sh_gu_, act_512_, T, I_MOE, sh_gu_sk, s_);
        int sh_dn_sk = sm75_matmul_splitk(lw.shexp_dn, act_512_, nullptr, d_sh_y_, T, d_split_sh_, s_);
        int mg = std::min(T * active_k, N_EXP);
        moe_grouped_gu_swiglu_quant_iq4xs(lw.d_exp_gu_slab, lw.exp_gu_stride, act_d_, moe_plan_, T, mg, I_MOE, D, s_, nullptr, nullptr, nullptr, lw.exp_gu_fmt, lw.d_exp_gu_off, lw.d_exp_gu_fmt);
        moe_grouped_dn_q4k(lw.d_exp_dn_slab, lw.exp_dn_stride, moe_plan_, T, mg, I_MOE, D, s_, active_k, nullptr, nullptr, nullptr, nullptr, lw.exp_dn_fmt, lw.d_exp_dn_off, lw.d_exp_dn_fmt);
        op_moe_combine_inject(d_R_, moe_plan_.dn_out, d_topk_w_, (sh_dn_sk > 1) ? d_split_sh_ : d_sh_y_, d_sh_gate_, d_inj_, T, D, HC, active_k, sh_dn_sk, s_);
        cudaStreamSynchronize(s_);
        int cnt[256] = {}; float maxw[256] = {};
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < active_k; ++k) {
                int e = h_id[t * active_k + k];
                float w = h_w[t * active_k + k];
                if (e >= 0) {
                    rank_w[k] += w;
                    cnt[e]++;
                    if (w > maxw[e]) maxw[e] = w;
                }
            }
        }
        for (int e = 0; e < 256; ++e) {
            if (cnt[e] > 0) tot_uniq += 1;
            if (cnt[e] == 1) {
                tot_sing += 1;
                for (int ti = 0; ti < 4; ++ti) if (maxw[e] < ths[ti]) sing_lt[ti] += 1;
            }
        }
    }
    std::fprintf(stderr, "=== [diag] MoE Routing Stats (40 layers avg, T=%d) ===\n", T);
    std::fprintf(stderr, "  rank avg weights [0..7]:");
    for (int k = 0; k < 8; ++k) std::fprintf(stderr, " %.3f", rank_w[k] / (L * T));
    std::fprintf(stderr, "\n  avg unique experts/layer=%.1f / %d | singletons=%.1f | sing<0.04=%.1f <0.06=%.1f <0.08=%.1f <0.10=%.1f\n",
                 tot_uniq / L, T * TOP_K, tot_sing / L, sing_lt[0] / L, sing_lt[1] / L, sing_lt[2] / L, sing_lt[3] / L);
}

bool Qwen4Sm75Engine::run_kernel_selftest() {
    flush_pending_commit();
    std::fprintf(stderr, "\n=== [selftest] Odyssey Kernel Bit-Exactness & 100-Iter CUDA-Graph Micro-Bench (fp16_gdn=%d, mega_v2=%d) ===\n",
                 (int)cfg_.gdn_fp16, (int)can_mega_hc_v2_);
    bool all_ok = true;

    // Helper: capture 50-iter CUDA Graph of `fn` and measure true zero-jitter GPU us/call!
    auto bench_us = [&](auto fn, int iters = 50) -> double {
        for (int w = 0; w < 3; ++w) fn();
        cudaStreamSynchronize(s_);
        cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal);
        for (int i = 0; i < iters; ++i) fn();
        cudaGraph_t g = nullptr;
        cudaStreamEndCapture(s_, &g);
        cudaGraphExec_t ge = nullptr;
        cudaGraphInstantiate(&ge, g, 0);
        cudaGraphDestroy(g);
        cudaGraphUpload(ge, s_);
        for (int w = 0; w < 2; ++w) cudaGraphLaunch(ge, s_);
        cudaStreamSynchronize(s_);
        cudaEvent_t ea, eb; cudaEventCreate(&ea); cudaEventCreate(&eb);
        cudaEventRecord(ea, s_);
        for (int r = 0; r < 3; ++r) cudaGraphLaunch(ge, s_);
        cudaEventRecord(eb, s_);
        cudaStreamSynchronize(s_);
        float ms = 0.0f; cudaEventElapsedTime(&ms, ea, eb);
        cudaEventDestroy(ea); cudaEventDestroy(eb);
        cudaGraphExecDestroy(ge);
        return (ms * 1000.0) / (double)(iters * 3);
    };

    // Prime realistic activations via a 16-tok prefill + 200ms GPU P0-boost clock warmup!
    const int32_t seed_toks[16] = {151644, 872, 198, 25008, 504, 220, 16, 311, 220, 17, 15, 13, 151645, 198, 151644, 77091};
    int32_t dummy_next = 0;
    prefill(seed_toks, 16, dummy_next);
    const int32_t test_toks[16] = {dummy_next, 1156, 6587, 220, 16, 310, 20, 15, 32, 33, 34, 35, 36, 37, 38, 39};
    embed_ram_.gather(test_toks, 16, h_x0_pin_);
    cudaMemcpyAsync(d_x0_, h_x0_pin_, (size_t)16 * D * 4, cudaMemcpyHostToDevice, s_);
    op_embed_broadcast_norm_quant(d_x0_, d_R_, layers_[0].hc_attn.d_norm, d_xn_, act_hd_, 16, D, EPS, s_);
    hc_down_silu_quant_v4_sm75(layers_[0].hc_attn.down_inj, act_hd_, d_inj_, act_lr_, d_split_, d_bar_state_, 16, s_);
    hc_up_mix_quant_sm75(layers_[0].hc_attn.up, act_lr_, d_xn_, d_mixed_, &act_d_, 16, D, HC, s_);
    // Burn ~150 ms of heavy GEMM to lock GPU boost clock at peak P0 before timing any kernel!
    for (int w = 0; w < 200; ++w) {
        sm75_matmul(layers_[0].gdn_qkvz, act_d_, nullptr, d_gdn_qkvz_sav_[0], 8, d_split_, s_);
    }
    cudaStreamSynchronize(s_);

    // ---- TEST 1: GDN Step Recurrence + Norm + Quant (V13 4cb Ref vs V14 8cb & 4cb-s16!) ----
    {
        const LayerWeights& lw = layers_[0]; // Layer 0 is GDN (gi = 0)
        const int gi = lw.gdn_idx;
        const size_t st_bytes = (size_t)GDN_HV * GDN_S * GDN_S * (cfg_.gdn_fp16 ? 2 : 4);
        std::vector<uint8_t> h_st_orig(st_bytes), h_st_ref(st_bytes), h_st_v2(st_bytes), h_st_t1_v2(st_bytes);
        cudaMemcpyAsync(h_st_orig.data(), d_gdn_states_[gi], st_bytes, cudaMemcpyDeviceToHost, s_);
        cudaStreamSynchronize(s_);

        sm75_matmul(lw.gdn_qkvz, act_d_, nullptr, d_gdn_qkvz_sav_[gi], 8, d_split_, s_);
        op_gdn_preprocess(d_gdn_qkvz_sav_[gi], (const half*)lw.gdn_ab.d_qs, d_mixed_, lw.d_conv_w, lw.d_dt_bias, lw.d_ssm_a,
                          d_gdn_convs_[gi], d_gdn_qkv_sav_[gi], d_gdn_gate_sav_[gi], d_gdn_beta_sav_[gi],
                          8, D, GDN_HK, GDN_HV, GDN_S, EPS, false, s_);
        cudaStreamSynchronize(s_);

        const int ts[3] = {1, 4, 8};
        for (int ti = 0; ti < 3; ++ti) {
            const int T = ts[ti];
            const bool use_tp = (T == 8);
            const int32_t h_tp[8] = {0, 0, 1, 0, 3, 1, 5, 0};
            if (use_tp) cudaMemcpyAsync(d_tree_parent_, h_tp, 8 * 4, cudaMemcpyHostToDevice, s_);
            const int32_t* tp = use_tp ? d_tree_parent_ : nullptr;
            float* piv = use_tp ? d_gdn_pivot_ : nullptr;

            // Run Ref (4cb)
            cudaMemcpyAsync(d_gdn_states_[gi], h_st_orig.data(), st_bytes, cudaMemcpyHostToDevice, s_);
            cudaMemsetAsync(d_bar_state_ + 16, 0, 32 * 4, s_);
            op_gdn_step_norm_quant_ref(d_gdn_states_[gi], d_gdn_qkv_sav_[gi], d_gdn_qkvz_sav_[gi],
                                       d_gdn_gate_sav_[gi], d_gdn_beta_sav_[gi], lw.d_ssm_norm,
                                       d_gdn_y_, act_4096_, d_gdn_ss_, d_bar_state_ + 16,
                                       T, GDN_HK, GDN_HV, GDN_S, EPS, (T == 1), s_, cfg_.gdn_fp16, use_tp, tp, piv);
            std::vector<float> y_ref(T * 4096);
            std::vector<int8_t> q_ref(T * 4096);
            std::vector<float2> ds_ref(T * 128);
            cudaMemcpyAsync(y_ref.data(), d_gdn_y_, T * 4096 * 4, cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(q_ref.data(), act_4096_.q_dp, T * 4096, cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(ds_ref.data(), act_4096_.ds, T * 128 * 8, cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(h_st_ref.data(), d_gdn_states_[gi], st_bytes, cudaMemcpyDeviceToHost, s_);
            cudaStreamSynchronize(s_);

            // Run V2 (8cb, s16 for FP16)
            cudaMemcpyAsync(d_gdn_states_[gi], h_st_orig.data(), st_bytes, cudaMemcpyHostToDevice, s_);
            cudaMemsetAsync(d_bar_state_ + 16, 0, 32 * 4, s_);
            op_gdn_step_norm_quant_8cb_test(d_gdn_states_[gi], d_gdn_qkv_sav_[gi], d_gdn_qkvz_sav_[gi],
                                            d_gdn_gate_sav_[gi], d_gdn_beta_sav_[gi], lw.d_ssm_norm,
                                            d_gdn_y_, act_4096_, d_gdn_ss_, d_bar_state_ + 16,
                                            T, GDN_HK, GDN_HV, GDN_S, EPS, (T == 1), s_, cfg_.gdn_fp16, use_tp, tp, piv);
            std::vector<float> y_v2(T * 4096);
            std::vector<int8_t> q_v2(T * 4096);
            std::vector<float2> ds_v2(T * 128);
            cudaMemcpyAsync(y_v2.data(), d_gdn_y_, T * 4096 * 4, cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(q_v2.data(), act_4096_.q_dp, T * 4096, cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(ds_v2.data(), act_4096_.ds, T * 128 * 8, cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(h_st_v2.data(), d_gdn_states_[gi], st_bytes, cudaMemcpyDeviceToHost, s_);
            cudaStreamSynchronize(s_);
            if (T == 1) h_st_t1_v2 = h_st_v2;

            float max_dy = 0.0f, max_st_err = 0.0f;
            int q_diffs = 0, t1_t8_st_diffs = 0;
            for (size_t i = 0; i < y_ref.size(); ++i) max_dy = std::max(max_dy, std::fabs(y_ref[i] - y_v2[i]));
            for (size_t i = 0; i < q_ref.size(); ++i) if (q_ref[i] != q_v2[i]) ++q_diffs;
            if (cfg_.gdn_fp16) {
                const uint16_t* a = reinterpret_cast<const uint16_t*>(h_st_ref.data());
                const uint16_t* b = reinterpret_cast<const uint16_t*>(h_st_v2.data());
                const size_t n = st_bytes / 2;
                for (size_t i = 0; i < n; ++i) {
                    if (a[i] != b[i]) {
                        float fa = __half2float(*reinterpret_cast<const half*>(&a[i]));
                        float fb = __half2float(*reinterpret_cast<const half*>(&b[i]));
                        max_st_err = std::max(max_st_err, std::fabs(fa - fb) * 0.0625f);
                    }
                }
            } else {
                const float* a = reinterpret_cast<const float*>(h_st_ref.data());
                const float* b = reinterpret_cast<const float*>(h_st_v2.data());
                for (size_t i = 0; i < st_bytes / 4; ++i) max_st_err = std::max(max_st_err, std::fabs(a[i] - b[i]));
            }
            if (T == 8) {
                for (size_t i = 0; i < st_bytes; ++i) if (h_st_t1_v2[i] != h_st_v2[i]) ++t1_t8_st_diffs;
            }

            cudaMemcpyAsync(d_gdn_states_[gi], h_st_orig.data(), st_bytes, cudaMemcpyHostToDevice, s_);
            double us_ref = bench_us([&]() {
                op_gdn_step_norm_quant_ref(d_gdn_states_[gi], d_gdn_qkv_sav_[gi], d_gdn_qkvz_sav_[gi],
                                           d_gdn_gate_sav_[gi], d_gdn_beta_sav_[gi], lw.d_ssm_norm,
                                           d_gdn_y_, act_4096_, d_gdn_ss_, d_bar_state_ + 16,
                                           T, GDN_HK, GDN_HV, GDN_S, EPS, (T == 1), s_, cfg_.gdn_fp16, false, nullptr, nullptr);
            });
            cudaMemcpyAsync(d_gdn_states_[gi], h_st_orig.data(), st_bytes, cudaMemcpyHostToDevice, s_);
            double us_v2 = bench_us([&]() {
                op_gdn_step_norm_quant_8cb_test(d_gdn_states_[gi], d_gdn_qkv_sav_[gi], d_gdn_qkvz_sav_[gi],
                                                d_gdn_gate_sav_[gi], d_gdn_beta_sav_[gi], lw.d_ssm_norm,
                                                d_gdn_y_, act_4096_, d_gdn_ss_, d_bar_state_ + 16,
                                                T, GDN_HK, GDN_HV, GDN_S, EPS, (T == 1), s_, cfg_.gdn_fp16, false, nullptr, nullptr);
            });
            double us_4s16 = 0.0;
            if (cfg_.gdn_fp16) {
                cudaMemcpyAsync(d_gdn_states_[gi], h_st_orig.data(), st_bytes, cudaMemcpyHostToDevice, s_);
                us_4s16 = bench_us([&]() {
                    op_gdn_step_norm_quant_4cb_s16(d_gdn_states_[gi], d_gdn_qkv_sav_[gi], d_gdn_qkvz_sav_[gi],
                                                   d_gdn_gate_sav_[gi], d_gdn_beta_sav_[gi], lw.d_ssm_norm,
                                                   d_gdn_y_, act_4096_, d_gdn_ss_, d_bar_state_ + 16,
                                                   T, GDN_HK, GDN_HV, GDN_S, EPS, (T == 1), s_, false, nullptr, nullptr);
                });
            }
            const float dy_tol = cfg_.gdn_fp16 ? 5e-5f : 1e-5f;
            const bool ok = (max_dy <= dy_tol) && (q_diffs == 0) && (max_st_err <= 1e-4f) && (t1_t8_st_diffs == 0);
            if (!ok) all_ok = false;
            std::fprintf(stderr, "  [GDN_step T=%d%s] %s | max_dy=%.2e max_st=%.2e q_diff=%d t1==t8_st=%d | 4cb=%.2f (30x=%.3f ms) -> 8cb=%.2f (30x=%.3f ms, %+.3f ms)",
                         T, use_tp ? "+tree" : "     ", ok ? "PASS" : "FAIL",
                         max_dy, max_st_err, q_diffs, t1_t8_st_diffs,
                         us_ref, us_ref * 0.030, us_v2, us_v2 * 0.030, (us_v2 - us_ref) * 0.030);
            if (cfg_.gdn_fp16) std::fprintf(stderr, " | 4cb_s16=%.2f (30x=%.3f ms)", us_4s16, us_4s16 * 0.030);
            std::fprintf(stderr, "\n");
        }
        cudaMemcpyAsync(d_gdn_states_[gi], h_st_orig.data(), st_bytes, cudaMemcpyHostToDevice, s_);
        cudaStreamSynchronize(s_);
    }

    // ---- TEST 2: HC (v1 vs v2-512t T=1) + Router (v1 vs v2-FP32 vs v2-HMMA T=4/8/16) ----
    if (can_mega_hc_v2_) {
        const LayerWeights& lw = layers_[1];
        const int active_k = cfg_.layer_topk(1);
        sm75_out_proj_hc_inject(layers_[0].gdn_out, act_4096_, d_inj_, d_R_, d_hc_ss_part_, 8, s_);
        cudaStreamSynchronize(s_);
        std::vector<float> mix_t1_v2(D), rl_t1_v2(N_EXP + 1);
        std::vector<int8_t> qdp_t1_v2(D);
        std::vector<int32_t> topk_t1_v2(active_k);

        const int ts[4] = {1, 4, 8, 16};
        for (int ti = 0; ti < 4; ++ti) {
            const int T = ts[ti];
            // Reference V13 path
            cudaMemsetAsync(d_bar_state_, 0, 16 * 4, s_);
            if (T == 1) {
                hc_mega_sm75(lw.hc_ffn.down_inj, lw.hc_ffn.up, d_R_, d_hc_ss_part_, lw.hc_ffn.d_norm, EPS,
                             d_xn_, act_hd_, d_inj_, d_mixed_, &act_d_, d_split_, d_bar_state_ + 10,
                             1, D, s_, lw.fwht_gu, &lw.router_sh, d_rlogits_, d_topk_ids_, d_topk_w_, d_sh_gate_,
                             N_EXP, active_k, cfg_.moe_drop_w);
            } else {
                op_hc_norm_quant_hiocc(d_R_, d_hc_ss_part_, lw.hc_ffn.d_norm, d_xn_, act_hd_, T, D, EPS, s_);
                hc_down_silu_quant_v4_sm75(lw.hc_ffn.down_inj, act_hd_, d_inj_, act_lr_, d_split_, d_bar_state_, T, s_);
                hc_up_mix_quant_sm75(lw.hc_ffn.up, act_lr_, d_xn_, d_mixed_, &act_d_, T, D, HC, s_, lw.fwht_gu);
                router_topk_v1_ref_sm75(lw.router_sh, d_mixed_, d_rlogits_, d_topk_ids_, d_topk_w_, d_sh_gate_,
                                        moe_plan_, d_bar_state_ + 9, T, N_EXP, active_k, s_, cfg_.moe_drop_w);
            }
            std::vector<float> mix_ref(T * D), inj_ref(T * 4), rl_ref(T * (N_EXP + 1));
            std::vector<int8_t> q_ref(T * D);
            std::vector<int32_t> tk_ref(T * active_k);
            cudaMemcpyAsync(mix_ref.data(), d_mixed_, T * D * 4, cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(inj_ref.data(), d_inj_, T * 4 * 4, cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(rl_ref.data(), d_rlogits_, T * (N_EXP + 1) * 4, cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(q_ref.data(), act_d_.q_dp, T * D, cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(tk_ref.data(), d_topk_ids_, T * active_k * 4, cudaMemcpyDeviceToHost, s_);
            cudaStreamSynchronize(s_);

            // Production Odyssey V14 path: T=1 mega_v2(512t, f16-X router); T>=4 L1-cached v4 HC + HMMA.1688.F32 Router!
            cudaMemsetAsync(d_bar_state_, 0, 16 * 4, s_);
            if (T == 1) {
                hc_mega_v2_sm75(lw.hc_ffn.down_inj, lw.hc_ffn.up, d_R_, d_hc_ss_part_, lw.hc_ffn.d_norm, EPS,
                                d_xn_, act_hd_, d_inj_, d_mixed_, &act_d_, d_split_, d_bar_state_ + 10,
                                1, D, s_, lw.fwht_gu, &lw.router_sh, d_rlogits_, d_topk_ids_, d_topk_w_, d_sh_gate_,
                                nullptr, N_EXP, active_k, cfg_.moe_drop_w);
            } else {
                op_hc_norm_quant_hiocc(d_R_, d_hc_ss_part_, lw.hc_ffn.d_norm, d_xn_, act_hd_, T, D, EPS, s_);
                hc_down_silu_quant_v4_sm75(lw.hc_ffn.down_inj, act_hd_, d_inj_, act_lr_, d_split_, d_bar_state_, T, s_);
                hc_up_mix_quant_sm75(lw.hc_ffn.up, act_lr_, d_xn_, d_mixed_, &act_d_, T, D, HC, s_, lw.fwht_gu);
                router_topk_v2_hmma_sm75(lw.router_sh, d_mixed_, d_rlogits_, d_topk_ids_, d_topk_w_, d_sh_gate_,
                                         moe_plan_, d_split_, d_bar_state_ + 9, T, N_EXP, active_k, s_, cfg_.moe_drop_w);
            }
            std::vector<float> mix_v2(T * D), inj_v2(T * 4), rl_v2(T * (N_EXP + 1));
            std::vector<int8_t> q_v2(T * D);
            std::vector<int32_t> tk_v2(T * active_k);
            cudaMemcpyAsync(mix_v2.data(), d_mixed_, T * D * 4, cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(inj_v2.data(), d_inj_, T * 4 * 4, cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(rl_v2.data(), d_rlogits_, T * (N_EXP + 1) * 4, cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(q_v2.data(), act_d_.q_dp, T * D, cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(tk_v2.data(), d_topk_ids_, T * active_k * 4, cudaMemcpyDeviceToHost, s_);
            cudaStreamSynchronize(s_);

            if (T == 1) { mix_t1_v2 = mix_v2; rl_t1_v2 = rl_v2; qdp_t1_v2 = q_v2; topk_t1_v2 = tk_v2; }

            float max_dm = 0.0f, max_di = 0.0f, max_dr = 0.0f;
            int tk_diffs = 0;
            for (size_t i = 0; i < mix_ref.size(); ++i) max_dm = std::max(max_dm, std::fabs(mix_ref[i] - mix_v2[i]));
            for (size_t i = 0; i < inj_ref.size(); ++i) max_di = std::max(max_di, std::fabs(inj_ref[i] - inj_v2[i]));
            for (size_t i = 0; i < rl_ref.size(); ++i) max_dr = std::max(max_dr, std::fabs(rl_ref[i] - rl_v2[i]));
            for (size_t i = 0; i < tk_ref.size(); ++i) if (tk_ref[i] != tk_v2[i]) ++tk_diffs;

            float t1_parity_m = 0.0f, t1_parity_r = 0.0f;
            int t1_parity_q = 0, t1_parity_tk = 0;
            if (T > 1) {
                for (int i = 0; i < D; ++i) {
                    t1_parity_m = std::max(t1_parity_m, std::fabs(mix_t1_v2[i] - mix_v2[i]));
                    if (qdp_t1_v2[i] != q_v2[i]) ++t1_parity_q;
                }
                for (int i = 0; i < N_EXP + 1; ++i) t1_parity_r = std::max(t1_parity_r, std::fabs(rl_t1_v2[i] - rl_v2[i]));
                for (int i = 0; i < active_k; ++i) if (topk_t1_v2[i] != tk_v2[i]) ++t1_parity_tk;
            }

            const bool ok = (max_dm <= 1e-4f) && (max_di <= 1e-4f) && (max_dr <= 2e-3f) && (tk_diffs == 0) &&
                            (T == 1 || (t1_parity_m == 0.0f && t1_parity_q == 0 && t1_parity_r == 0.0f && t1_parity_tk == 0));
            if (!ok) all_ok = false;

            if (T == 1) {
                double us_ref_r = bench_us([&]() {
                    hc_mega_sm75(lw.hc_ffn.down_inj, lw.hc_ffn.up, d_R_, d_hc_ss_part_, lw.hc_ffn.d_norm, EPS,
                                 d_xn_, act_hd_, d_inj_, d_mixed_, &act_d_, d_split_, d_bar_state_ + 10,
                                 1, D, s_, lw.fwht_gu, &lw.router_sh, d_rlogits_, d_topk_ids_, d_topk_w_, d_sh_gate_,
                                 N_EXP, active_k, cfg_.moe_drop_w);
                });
                double us_v2_r = bench_us([&]() {
                    hc_mega_v2_sm75(lw.hc_ffn.down_inj, lw.hc_ffn.up, d_R_, d_hc_ss_part_, lw.hc_ffn.d_norm, EPS,
                                    d_xn_, act_hd_, d_inj_, d_mixed_, &act_d_, d_split_, d_bar_state_ + 10,
                                    1, D, s_, lw.fwht_gu, &lw.router_sh, d_rlogits_, d_topk_ids_, d_topk_w_, d_sh_gate_,
                                    nullptr, N_EXP, active_k, cfg_.moe_drop_w);
                });
                double us_ref_a = bench_us([&]() {
                    hc_mega_sm75(lw.hc_attn.down_inj, lw.hc_attn.up, d_R_, d_hc_ss_part_, lw.hc_attn.d_norm, EPS,
                                 d_xn_, act_hd_, d_inj_, d_mixed_, &act_d_, d_split_, d_bar_state_ + 10, 1, D, s_, false);
                });
                double us_v2_a = bench_us([&]() {
                    hc_mega_v2_sm75(lw.hc_attn.down_inj, lw.hc_attn.up, d_R_, d_hc_ss_part_, lw.hc_attn.d_norm, EPS,
                                    d_xn_, act_hd_, d_inj_, d_mixed_, &act_d_, d_split_, d_bar_state_ + 10, 1, D, s_, false);
                });
                double tot_ref = (40.0 * us_ref_r + 41.0 * us_ref_a) * 0.001;
                double tot_v2  = (40.0 * us_v2_r  + 41.0 * us_v2_a)  * 0.001;
                std::fprintf(stderr, "  [HC+Rtr  T=1 ] %s | vsRef: dm=%.2e dr=%.2e tkDiff=%d | 81HC+40Rtr: %.3f -> %.3f ms (%+.3f ms)\n",
                             ok ? "PASS" : "FAIL", max_dm, max_dr, tk_diffs, tot_ref, tot_v2, tot_v2 - tot_ref);
            } else {
                double u_rt1  = bench_us([&]() { router_topk_v1_ref_sm75(lw.router_sh, d_mixed_, d_rlogits_, d_topk_ids_, d_topk_w_, d_sh_gate_, moe_plan_, d_bar_state_ + 9, T, N_EXP, active_k, s_, cfg_.moe_drop_w); });
                double u_rt2f = bench_us([&]() { router_topk_v2_fp32_sm75(lw.router_sh, d_mixed_, d_rlogits_, d_topk_ids_, d_topk_w_, d_sh_gate_, moe_plan_, d_bar_state_ + 9, T, N_EXP, active_k, s_, cfg_.moe_drop_w); });
                double u_rt2h = bench_us([&]() { router_topk_v2_hmma_sm75(lw.router_sh, d_mixed_, d_rlogits_, d_topk_ids_, d_topk_w_, d_sh_gate_, moe_plan_, d_split_, d_bar_state_ + 9, T, N_EXP, active_k, s_, cfg_.moe_drop_w); });
                std::fprintf(stderr, "  [Router  T=%-2d] %s | T1==T%d: dm=%.1e dq=%d dr=%.2e dtk=%d | v1=%.2f v2fp32=%.2f hmma=%.2f us (40x: %.3f -> %.3f ms, %+.3f ms)\n",
                             T, ok ? "PASS" : "FAIL", T, t1_parity_m, t1_parity_q, t1_parity_r, t1_parity_tk,
                             u_rt1, u_rt2f, u_rt2h, u_rt1 * 0.040, u_rt2h * 0.040, (u_rt2h - u_rt1) * 0.040);
                double u_nm = bench_us([&]() { op_hc_norm_quant_hiocc(d_R_, d_hc_ss_part_, lw.hc_ffn.d_norm, d_xn_, act_hd_, T, D, EPS, s_); });
                double u_dn = bench_us([&]() { hc_down_silu_quant_v4_sm75(lw.hc_ffn.down_inj, act_hd_, d_inj_, act_lr_, d_split_, d_bar_state_, T, s_); });
                double u_up = bench_us([&]() { hc_up_mix_quant_sm75(lw.hc_ffn.up, act_lr_, d_xn_, d_mixed_, &act_d_, T, D, HC, s_, lw.fwht_gu); });
                std::fprintf(stderr, "  [HC_T%-2d  81x ] norm=%.2f down=%.2f up=%.2f us (81x=%.3f ms)\n",
                             T, u_nm, u_dn, u_up, (u_nm + u_dn + u_up) * 0.081);
            }
        }

        // ---- TEST 3: MoE Grouped GU + DN (2x-occupancy __launch_bounds__) Micro-Bench ----
        for (int T : {4, 8}) {
            op_hc_norm_quant_hiocc(d_R_, d_hc_ss_part_, lw.hc_ffn.d_norm, d_xn_, act_hd_, T, D, EPS, s_);
            hc_down_silu_quant_v4_sm75(lw.hc_ffn.down_inj, act_hd_, d_inj_, act_lr_, d_split_, d_bar_state_, T, s_);
            hc_up_mix_quant_sm75(lw.hc_ffn.up, act_lr_, d_xn_, d_mixed_, &act_d_, T, D, HC, s_, lw.fwht_gu);
            router_topk_v2_hmma_sm75(lw.router_sh, d_mixed_, d_rlogits_, d_topk_ids_, d_topk_w_, d_sh_gate_,
                                     moe_plan_, d_split_, d_bar_state_ + 9, T, N_EXP, active_k, s_, cfg_.moe_drop_w);
            cudaStreamSynchronize(s_);
            const int mg = std::min(N_EXP, T * active_k);
            double u_gu = bench_us([&]() {
                moe_grouped_gu_swiglu_quant_iq4xs(lw.d_exp_gu_slab, lw.exp_gu_stride, act_d_, moe_plan_,
                                                  T, mg, I_MOE, D, s_, &lw.shexp_gu, act_512_.q_dp, act_512_.ds,
                                                  lw.exp_gu_fmt, lw.d_exp_gu_off, lw.d_exp_gu_fmt, lw.fwht_dn);
            });
            double u_dn = bench_us([&]() {
                moe_grouped_dn_q4k(lw.d_exp_dn_slab, lw.exp_dn_stride, moe_plan_, T, mg, I_MOE, D, s_, active_k,
                                   &lw.shexp_dn, act_512_.q_dp, act_512_.ds, d_sh_y_,
                                   lw.exp_dn_fmt, lw.d_exp_dn_off, lw.d_exp_dn_fmt);
            });
            std::fprintf(stderr, "  [MoE_Grp T=%-2d] GU=%.2f us (40x=%.3f ms) | DN=%.2f us (40x=%.3f ms) | Sum=%.3f ms\n",
                         T, u_gu, u_gu * 0.040, u_dn, u_dn * 0.040, (u_gu + u_dn) * 0.040);
        }
    }

    // ---- TEST 4: Full-Model 40-Layer End-to-End Parity: T=1 (sequential) vs T=2, T=4, T=8 ----
    {
        const int32_t seq_toks[8] = {dummy_next, 1156, 6587, 220, 16, 310, 20, 15};
        std::vector<float> R_t1(8 * HD);
        std::vector<int32_t> arg_t1(8);
        reset();
        int32_t pnext = 0;
        prefill(seed_toks, 16, pnext);
        for (int i = 0; i < 8; ++i) {
            int32_t nx = 0;
            step_t1(seq_toks[i], nx);
            arg_t1[i] = nx;
            cudaMemcpy(R_t1.data() + (size_t)i * HD, d_R_, HD * sizeof(float), cudaMemcpyDeviceToHost);
        }
        for (int T : {2, 4, 8}) {
            reset();
            prefill(seed_toks, 16, pnext);
            embed_ram_.gather(seq_toks, T, h_x0_pin_);
            if (!cfg_.ple_gguf.empty()) ple_ram_.gather(seq_toks, T, ple_ctx_, h_ple_pin_);
            h_meta_pin_[0] = pos_;
            for (int i = 0; i < T; ++i) {
                h_meta_pin_[1 + i]  = seq_toks[i];
                h_meta_pin_[64 + i] = i - 1;
                h_meta_pin_[80 + i] = i;
                reinterpret_cast<uint32_t*>(h_meta_pin_)[96 + i] = (1u << (i + 1)) - 1u;
            }
            cudaMemcpyAsync(d_pos0_,        h_meta_pin_,      4,     cudaMemcpyHostToDevice, s_);
            cudaMemcpyAsync(d_draft_ids_,   h_meta_pin_ + 1,  T * 4, cudaMemcpyHostToDevice, s_);
            cudaMemcpyAsync(d_tree_parent_, h_meta_pin_ + 64, T * 4, cudaMemcpyHostToDevice, s_);
            cudaMemcpyAsync(d_tree_depth_,  h_meta_pin_ + 80, T * 4, cudaMemcpyHostToDevice, s_);
            cudaMemcpyAsync(d_tree_mask_,   h_meta_pin_ + 96, T * 4, cudaMemcpyHostToDevice, s_);
            cudaMemcpyAsync(d_x0_,          h_x0_pin_, (size_t)T * D * 4, cudaMemcpyHostToDevice, s_);
            if (!cfg_.ple_gguf.empty()) cudaMemcpyAsync(d_ple_emb_, h_ple_pin_, (size_t)T * D * 4, cudaMemcpyHostToDevice, s_);
            record_forward(T, false, true, false, s_);
            std::vector<float> R_tn((size_t)T * HD);
            std::vector<int32_t> arg_tn(T);
            cudaMemcpyAsync(R_tn.data(), d_R_, (size_t)T * HD * sizeof(float), cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(arg_tn.data(), d_argmax_, T * sizeof(int32_t), cudaMemcpyDeviceToHost, s_);
            cudaStreamSynchronize(s_);
            int arg_diffs = 0;
            float max_dr_all = 0.0f;
            std::fprintf(stderr, "  [Full40L T=%d] ", T);
            for (int i = 0; i < T; ++i) {
                float md = 0.0f;
                for (int k = 0; k < HD; ++k) md = std::max(md, std::fabs(R_t1[(size_t)i * HD + k] - R_tn[(size_t)i * HD + k]));
                max_dr_all = std::max(max_dr_all, md);
                if (arg_t1[i] != arg_tn[i]) ++arg_diffs;
                std::fprintf(stderr, "t%d=%.2e%s ", i, md, (arg_t1[i] != arg_tn[i]) ? "!" : "");
            }
            const bool ok40 = (arg_diffs == 0) && (max_dr_all < 5e-3f);
            if (!ok40) all_ok = false;
            std::fprintf(stderr, "| arg_diff=%d -> %s\n", arg_diffs, ok40 ? "PASS" : "FAIL");
            if (!ok40 && T == 4) {
                std::fprintf(stderr, "  [Bisect T=1 vs T=4 on t0]:\n");
                for (int sl = 0; sl < L; ++sl) {
                    auto run_stop = [&](int Tb, int stg, std::vector<float>& out_r, std::vector<float>& out_m, std::vector<float>& out_rl) {
                        reset(); prefill(seed_toks, 16, pnext);
                        embed_ram_.gather(seq_toks, Tb, h_x0_pin_);
                        if (!cfg_.ple_gguf.empty()) ple_ram_.gather(seq_toks, Tb, ple_ctx_, h_ple_pin_);
                        h_meta_pin_[0] = pos_;
                        for (int i = 0; i < Tb; ++i) {
                            h_meta_pin_[1 + i] = seq_toks[i]; h_meta_pin_[64 + i] = i - 1; h_meta_pin_[80 + i] = i;
                            reinterpret_cast<uint32_t*>(h_meta_pin_)[96 + i] = (1u << (i + 1)) - 1u;
                        }
                        cudaMemcpyAsync(d_pos0_, h_meta_pin_, 4, cudaMemcpyHostToDevice, s_);
                        cudaMemcpyAsync(d_draft_ids_, h_meta_pin_ + 1, Tb * 4, cudaMemcpyHostToDevice, s_);
                        cudaMemcpyAsync(d_tree_parent_, h_meta_pin_ + 64, Tb * 4, cudaMemcpyHostToDevice, s_);
                        cudaMemcpyAsync(d_tree_depth_, h_meta_pin_ + 80, Tb * 4, cudaMemcpyHostToDevice, s_);
                        cudaMemcpyAsync(d_tree_mask_, h_meta_pin_ + 96, Tb * 4, cudaMemcpyHostToDevice, s_);
                        cudaMemcpyAsync(d_x0_, h_x0_pin_, (size_t)Tb * D * 4, cudaMemcpyHostToDevice, s_);
                        if (!cfg_.ple_gguf.empty()) cudaMemcpyAsync(d_ple_emb_, h_ple_pin_, (size_t)Tb * D * 4, cudaMemcpyHostToDevice, s_);
                        record_forward(Tb, false, false, false, s_, 0, true, false, false, -1, nullptr, sl, stg);
                        out_r.resize(HD); out_m.resize(D); out_rl.resize(N_EXP + 1);
                        cudaMemcpyAsync(out_r.data(), d_R_, HD * 4, cudaMemcpyDeviceToHost, s_);
                        cudaMemcpyAsync(out_m.data(), d_mixed_, D * 4, cudaMemcpyDeviceToHost, s_);
                        cudaMemcpyAsync(out_rl.data(), d_rlogits_, (N_EXP + 1) * 4, cudaMemcpyDeviceToHost, s_);
                        cudaStreamSynchronize(s_);
                    };
                    std::vector<float> r1, m1, rl1, r4, m4, rl4;
                    run_stop(1, 0, r1, m1, rl1);
                    run_stop(4, 0, r4, m4, rl4);
                    float dr = 0.0f;
                    for (int k = 0; k < HD; ++k) dr = std::max(dr, std::fabs(r1[k] - r4[k]));
                    if (dr > 1e-4f || sl < 2) {
                        std::fprintf(stderr, "    L%02d (%s): end_dR=%.3e", sl, layers_[sl].is_qsa ? "QSA" : "GDN", dr);
                        if (dr > 1e-4f) {
                            for (int stg = 1; stg <= 3; ++stg) {
                                run_stop(1, stg, r1, m1, rl1);
                                run_stop(4, stg, r4, m4, rl4);
                                float sdr = 0.0f, sdm = 0.0f, sdrl = 0.0f;
                                for (int k = 0; k < HD; ++k) sdr = std::max(sdr, std::fabs(r1[k] - r4[k]));
                                for (int k = 0; k < D; ++k) sdm = std::max(sdm, std::fabs(m1[k] - m4[k]));
                                for (int k = 0; k <= N_EXP; ++k) sdrl = std::max(sdrl, std::fabs(rl1[k] - rl4[k]));
                                std::fprintf(stderr, " | stg%d(dR=%.2e,dM=%.2e,dRL=%.2e)", stg, sdr, sdm, sdrl);
                            }
                            std::fprintf(stderr, "\n");
                            break;
                        }
                        std::fprintf(stderr, "\n");
                    }
                }
            }
        }
    }

    // ---- TEST 5: Canto II-A QSA Verify Split-K & grid.z Ablation (136 V13 vs 136z vs 68z vs 34z) ----
    if (cfg_.kv_qmode == 1 && !tiered_kv_.is_ready()) {
        const LayerWeights& qlw = layers_[3]; // Layer 3 is QSA (qi = 0)
        const int qi = qlw.qsa_idx;
        const int kv_cap = kv_cap_toks();
        const int sim_pos = std::min(3840, kv_cap - 64); // 60 blocks in 4K ctx
        const int n_avail_blks = std::max(1, (sim_pos >> 6));
        const int sp_stride = 3200;
        int32_t* d_bl_tmp = nullptr;
        int32_t* d_nb_tmp = nullptr;
        cudaMalloc(&d_bl_tmp, (size_t)QSA_NKV * sp_stride * sizeof(int32_t));
        cudaMalloc(&d_nb_tmp, (size_t)QSA_NKV * sizeof(int32_t));
        std::vector<int32_t> h_bl((size_t)QSA_NKV * sp_stride, 0);
        for (int kh = 0; kh < QSA_NKV; ++kh) {
            for (int i = 0; i < sp_stride; ++i) h_bl[(size_t)kh * sp_stride + i] = (i * 7 + kh * 3) % n_avail_blks;
        }
        cudaMemcpyAsync(d_bl_tmp, h_bl.data(), h_bl.size() * 4, cudaMemcpyHostToDevice, s_);
        // Populate realistic Q/K/V at sim_pos
        h_meta_pin_[0] = sim_pos;
        cudaMemcpyAsync(d_pos0_, h_meta_pin_, 4, cudaMemcpyHostToDevice, s_);
        embed_ram_.gather(test_toks, 16, h_x0_pin_);
        cudaMemcpyAsync(d_x0_, h_x0_pin_, (size_t)16 * D * 4, cudaMemcpyHostToDevice, s_);
        op_embed_broadcast_norm_quant(d_x0_, d_R_, qlw.hc_attn.d_norm, d_xn_, act_hd_, 16, D, EPS, s_);
        hc_down_silu_quant_v4_sm75(qlw.hc_attn.down_inj, act_hd_, d_inj_, act_lr_, d_split_, d_bar_state_, 16, s_);
        hc_up_mix_quant_sm75(qlw.hc_attn.up, act_lr_, d_xn_, d_mixed_, &act_d_, 16, D, HC, s_);
        sm75_matmul(qlw.qsa_qkv, act_d_, nullptr, d_qsa_qkv_, 16, d_split_, s_);
        op_qsa_norm_rope_kv_append(d_qsa_qkv_, qlw.d_q_norm, qlw.d_k_norm, d_qsa_qrot_,
                                   d_qsa_k_[qi], d_qsa_v_[qi], d_pos0_, 16, kv_cap,
                                   QSA_NH, QSA_NKV, QSA_HD, QSA_ROT, ROPE_THETA, EPS, s_, nullptr, 1, 0);
        cudaStreamSynchronize(s_);
        struct QsaCase { const char* name; int n_blks; int pos_override; };
        const QsaCase qcases[4] = {{"DENSE81", -1, 81}, {"DENSE4K", -1, sim_pos}, {"SP135  ", 135, sim_pos}, {"D200K  ", 3125, sim_pos}};
        for (int ci = 0; ci < 4; ++ci) {
            h_meta_pin_[0] = qcases[ci].pos_override;
            cudaMemcpyAsync(d_pos0_, h_meta_pin_, 4, cudaMemcpyHostToDevice, s_);
            const bool is_sp = (qcases[ci].n_blks > 0);
            if (is_sp) {
                int32_t h_nb[2] = {qcases[ci].n_blks, qcases[ci].n_blks};
                cudaMemcpyAsync(d_nb_tmp, h_nb, sizeof(h_nb), cudaMemcpyHostToDevice, s_);
            }
            const int32_t* blp = is_sp ? d_bl_tmp : nullptr;
            const int32_t* nbp = is_sp ? d_nb_tmp : nullptr;
            const int bstr     = is_sp ? sp_stride : 512;
            const int niters   = (qcases[ci].n_blks > 1000) ? 10 : 30;
            for (int T : {1, 4, 8, 16}) {
                std::vector<float> y_m[4];
                double ms10[4] = {};
                for (int md = 0; md < 4; ++md) {
                    op_qsa_attn_gate_quant_v2_test(d_qsa_qrot_, d_qsa_qkv_, d_qsa_k_[qi], d_qsa_v_[qi],
                                                   d_pos0_, T, kv_cap, QSA_NH, QSA_NKV, QSA_HD,
                                                   d_qsa_scr_, d_qsa_out_, act_4096_, s_, md, nullptr, nullptr, blp, nbp, 0, bstr);
                    y_m[md].resize((size_t)T * 4096);
                    cudaMemcpyAsync(y_m[md].data(), d_qsa_out_, (size_t)T * 4096 * 4, cudaMemcpyDeviceToHost, s_);
                    cudaStreamSynchronize(s_);
                    double us = bench_us([&]() {
                        op_qsa_attn_gate_quant_v2_test(d_qsa_qrot_, d_qsa_qkv_, d_qsa_k_[qi], d_qsa_v_[qi],
                                                       d_pos0_, T, kv_cap, QSA_NH, QSA_NKV, QSA_HD,
                                                       d_qsa_scr_, d_qsa_out_, act_4096_, s_, md, nullptr, nullptr, blp, nbp, 0, bstr);
                    }, niters);
                    ms10[md] = us * 0.010;
                }
                float err1 = 0.0f, err2 = 0.0f, err3 = 0.0f;
                for (size_t i = 0; i < y_m[0].size(); ++i) {
                    err1 = std::max(err1, std::fabs(y_m[0][i] - y_m[1][i]));
                    err2 = std::max(err2, std::fabs(y_m[1][i] - y_m[2][i]));
                    err3 = std::max(err3, std::fabs(y_m[0][i] - y_m[3][i]));
                }
                const bool qok = (err1 < 1e-4f) && (err2 < 1e-4f) && (err3 < 1e-4f);
                if (!qok) all_ok = false;
                std::fprintf(stderr, "  [QSA_%s T=%-2d] %s | e68=%.1e eSw=%.1e e34=%.1e | 10x: 136=%.3f 68=%.3f 68sw=%.3f 34sw=%.3f\n",
                             qcases[ci].name, T, qok ? "PASS" : "FAIL", err1, err2, err3, ms10[0], ms10[1], ms10[2], ms10[3]);
            }
        }
        cudaFree(d_bl_tmp);
        cudaFree(d_nb_tmp);

        // ---- TEST 5B: v16 Pillar I Pure INT8 DP4A Quest Selector Top-K Parity & 200K Cold-L2 Speedup ----
        {
            constexpr int kSelBlks = 3125; // 200,000 tokens
            constexpr int kSelK    = 100;
            const size_t env_bytes = (size_t)kSelBlks * QSA_NKV * QSA_ENV_BLK_BYTES;
            half* d_kmin_t = nullptr; half* d_kmax_t = nullptr;
            float* d_sc_t = nullptr; int32_t* d_bl_s = nullptr; int32_t* d_nb_s = nullptr;
            int32_t* d_pg_s = nullptr; int32_t* d_pos_s = nullptr;
            cudaMalloc(&d_kmin_t, env_bytes);
            cudaMalloc(&d_kmax_t, env_bytes);
            cudaMalloc(&d_sc_t, (size_t)QSA_NKV * 16384 * sizeof(float));
            cudaMalloc(&d_bl_s, (size_t)QSA_NKV * 512 * sizeof(int32_t));
            cudaMalloc(&d_nb_s, (size_t)QSA_NKV * sizeof(int32_t));
            cudaMalloc(&d_pg_s, (size_t)QSA_NKV * sizeof(int32_t));
            cudaMalloc(&d_pos_s, sizeof(int32_t));
            std::vector<uint8_t> h_mn(env_bytes), h_mx(env_bytes);
            uint32_t rng = 0x12345678u;
            auto nxt = [&]() -> uint32_t { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
            for (int b = 0; b < kSelBlks; ++b) {
                const float blk_amp = 0.02f + 0.08f * ((b % 37 == 11) ? 3.5f : (float)(nxt() & 255u) / 255.0f);
                for (int kh = 0; kh < QSA_NKV; ++kh) {
                    const size_t off = ((size_t)b * QSA_NKV + kh) * QSA_ENV_BLK_BYTES;
                    for (int sb = 0; sb < 2; ++sb) {
                        for (int d = 0; d < 256; ++d) {
                            int a = (int)(nxt() % 201u) - 100;
                            int c = (int)(nxt() % 201u) - 100;
                            int lo = std::min(a, c), hi = std::max(a, c);
                            reinterpret_cast<int8_t*>(h_mn.data() + off + sb * 256)[d] = (int8_t)lo;
                            reinterpret_cast<int8_t*>(h_mx.data() + off + sb * 256)[d] = (int8_t)hi;
                        }
                        for (int sg = 0; sg < 8; ++sg) {
                            float sc = blk_amp * (0.5f + (float)(nxt() & 127u) / 127.0f);
                            uint16_t h16 = __half_as_ushort(__float2half(sc));
                            uint8_t* dst = (sb == 0 ? h_mn.data() : h_mx.data()) + off + 512 + sg * 2;
                            dst[0] = (uint8_t)(h16 & 0xFFu); dst[1] = (uint8_t)(h16 >> 8);
                        }
                    }
                }
            }
            cudaMemcpyAsync(d_kmin_t, h_mn.data(), env_bytes, cudaMemcpyHostToDevice, s_);
            cudaMemcpyAsync(d_kmax_t, h_mx.data(), env_bytes, cudaMemcpyHostToDevice, s_);
            int32_t h_pos200k = kSelBlks * 64;
            cudaMemcpyAsync(d_pos_s, &h_pos200k, 4, cudaMemcpyHostToDevice, s_);

            std::vector<int32_t> bl_res[3];
            int32_t nb_res[3][2] = {};
            double ms_sel10[3] = {};
            cudaEvent_t sa, sb; cudaEventCreate(&sa); cudaEventCreate(&sb);
            for (int md = 0; md < 3; ++md) {
                cudaMemsetAsync(d_pg_s, 0xFF, QSA_NKV * 4, s_);
                op_qsa_sparse_select_test(d_qsa_qrot_, d_kmin_t, d_kmax_t, d_pos_s, d_pg_s, d_sc_t,
                                          d_bl_s, d_nb_s, kSelK, QSA_NKV, md, s_, kSelK, false);
                bl_res[md].resize((size_t)QSA_NKV * 512);
                cudaMemcpyAsync(bl_res[md].data(), d_bl_s, bl_res[md].size() * 4, cudaMemcpyDeviceToHost, s_);
                cudaMemcpyAsync(nb_res[md], d_nb_s, sizeof(nb_res[md]), cudaMemcpyDeviceToHost, s_);
                cudaStreamSynchronize(s_);
                // Warmup + time 10 layers (6.6 MB envelope > 5.5 MB L2 -> cold-L2 every pass!)
                for (int w = 0; w < 2; ++w) {
                    cudaMemsetAsync(d_pg_s, 0xFF, QSA_NKV * 4, s_);
                    op_qsa_sparse_select_test(d_qsa_qrot_, d_kmin_t, d_kmax_t, d_pos_s, d_pg_s, d_sc_t,
                                              d_bl_s, d_nb_s, kSelK, QSA_NKV, md, s_, kSelK, false);
                }
                cudaStreamSynchronize(s_);
                cudaEventRecord(sa, s_);
                for (int r = 0; r < 10; ++r) {
                    cudaMemsetAsync(d_pg_s, 0xFF, QSA_NKV * 4, s_);
                    op_qsa_sparse_select_test(d_qsa_qrot_, d_kmin_t, d_kmax_t, d_pos_s, d_pg_s, d_sc_t,
                                              d_bl_s, d_nb_s, kSelK, QSA_NKV, md, s_, kSelK, false);
                }
                cudaEventRecord(sb, s_);
                cudaEventSynchronize(sb);
                float ms = 0.0f; cudaEventElapsedTime(&ms, sa, sb);
                ms_sel10[md] = ms;
            }
            cudaEventDestroy(sa); cudaEventDestroy(sb);
            int hit68 = 0, hit136 = 0, tot_mid = 0;
            for (int kh = 0; kh < QSA_NKV; ++kh) {
                const int nb0 = nb_res[0][kh];
                for (int i = 2; i < nb0 - 32; ++i) {
                    int b0 = bl_res[0][kh * 512 + i];
                    tot_mid++;
                    for (int j = 2; j < nb_res[1][kh] - 32; ++j) if (bl_res[1][kh * 512 + j] == b0) { hit68++; break; }
                    for (int j = 2; j < nb_res[2][kh] - 32; ++j) if (bl_res[2][kh * 512 + j] == b0) { hit136++; break; }
                }
            }
            const double ov68  = 100.0 * hit68  / std::max(1, tot_mid);
            const double ov136 = 100.0 * hit136 / std::max(1, tot_mid);
            const bool sok = (ov68 >= 98.0) && (ov136 >= 98.0);
            if (!sok) all_ok = false;
            std::fprintf(stderr, "  [QSA_SEL_200K] %s | TopK overlap: dp4a68=%.2f%% dp4a136=%.2f%% | 10x: fp32=%.3fms dp4a68=%.3fms (%.2fx) dp4a136=%.3fms (%.2fx)\n",
                         sok ? "PASS" : "FAIL", ov68, ov136, ms_sel10[0], ms_sel10[1], ms_sel10[0] / std::max(ms_sel10[1], 1e-4),
                         ms_sel10[2], ms_sel10[0] / std::max(ms_sel10[2], 1e-4));
            cudaFree(d_kmin_t); cudaFree(d_kmax_t); cudaFree(d_sc_t);
            cudaFree(d_bl_s); cudaFree(d_nb_s); cudaFree(d_pg_s); cudaFree(d_pos_s);
        }
    }

    // ---- TEST 6/7/8: Canto II-B Zero-smW IMMA.8816.S32 Prefill Roofline Ablation (MoE_GU, MoE_DN, Dense!) ----
    if (ensure_prefill_slab() && pf_cap_T_ >= 512) {
        const int Tpf = pf_cap_T_;
        const LayerWeights& lw = layers_[1];
        const int active_k = cfg_.layer_topk(1);
        std::vector<int32_t> pf_toks(Tpf);
        for (int i = 0; i < Tpf; ++i) pf_toks[i] = 100 + ((i * 137 + 19) % 40000);
        embed_ram_.gather(pf_toks.data(), Tpf, h_pf_x0_pin_[0]);
        cudaMemcpyAsync(pf_x0_, h_pf_x0_pin_[0], (size_t)Tpf * D * 4, cudaMemcpyHostToDevice, s_);
        op_embed_broadcast_norm_quant_f16xn(pf_x0_, pf_R_, lw.hc_ffn.d_norm, pf_xn_h_, pf_act_hd_, Tpf, D, EPS, s_);
        // Canto VIII Unit Parity Test: hc_down_silu_quant_prefill_imma + hc_up_mix_quant_prefill_f16xn_imma at T=42, 98, Tpf!
        for (int t_chk : {42, 98, Tpf}) {
            const int t_ref = std::max(t_chk, 64);
            op_embed_broadcast_norm_quant_f16xn(pf_x0_, pf_R_, lw.hc_ffn.d_norm, pf_xn_h_, pf_act_hd_, t_ref, D, EPS, s_);
            // Reference: exact IMMA sm75_prefill_matmul (T>=64) + op_hc_down_silu_quant
            sm75_prefill_matmul(lw.hc_ffn.down_inj, pf_act_hd_, nullptr, pf_down_inj_, t_ref, s_);
            op_hc_down_silu_quant(pf_down_inj_, pf_inj_, true, pf_act_lr_, t_ref, LR, HC, 1, s_);
            std::vector<int8_t> lr_dp_ref((size_t)t_chk * LR);
            std::vector<float2> lr_ds_ref((size_t)t_chk * (LR >> 5));
            std::vector<float>  inj_ref((size_t)t_chk * HC);
            cudaMemcpyAsync(lr_dp_ref.data(), pf_act_lr_.q_dp, lr_dp_ref.size(), cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(lr_ds_ref.data(), pf_act_lr_.ds, lr_ds_ref.size() * sizeof(float2), cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(inj_ref.data(), pf_inj_, inj_ref.size() * 4, cudaMemcpyDeviceToHost, s_);
            cudaStreamSynchronize(s_);
            // New fused IMMA hc_down at exact t_chk
            cudaMemsetAsync(pf_act_lr_.q_dp, 0, lr_dp_ref.size(), s_);
            cudaMemsetAsync(pf_act_lr_.ds, 0, lr_ds_ref.size() * sizeof(float2), s_);
            cudaMemsetAsync(pf_inj_, 0, inj_ref.size() * 4, s_);
            hc_down_silu_quant_prefill_imma_sm75(lw.hc_ffn.down_inj, pf_act_hd_, pf_inj_, pf_act_lr_, t_chk, s_);
            std::vector<int8_t> lr_dp_new((size_t)t_chk * LR);
            std::vector<float2> lr_ds_new((size_t)t_chk * (LR >> 5));
            std::vector<float>  inj_new((size_t)t_chk * HC);
            cudaMemcpyAsync(lr_dp_new.data(), pf_act_lr_.q_dp, lr_dp_new.size(), cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(lr_ds_new.data(), pf_act_lr_.ds, lr_ds_new.size() * sizeof(float2), cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(inj_new.data(), pf_inj_, inj_new.size() * 4, cudaMemcpyDeviceToHost, s_);
            cudaStreamSynchronize(s_);
            double md_inj = 0.0, md_lr = 0.0, md_lrd = 0.0;
            int max_qi_diff = 0;
            for (size_t i = 0; i < inj_ref.size(); ++i) md_inj = std::max(md_inj, (double)std::fabs(inj_ref[i] - inj_new[i]));
            for (int t = 0; t < t_chk; ++t) for (int k = 0; k < LR; ++k) {
                const int qr = (int)lr_dp_ref[(size_t)t * LR + k];
                const int qn = (int)lr_dp_new[(size_t)t * LR + k];
                const float dr = lr_ds_ref[(size_t)t * (LR >> 5) + (k >> 5)].x;
                const float dn = lr_ds_new[(size_t)t * (LR >> 5) + (k >> 5)].x;
                max_qi_diff = std::max(max_qi_diff, std::abs(qr - qn));
                md_lrd = std::max(md_lrd, (double)std::fabs(dr - dn));
                float a = (float)qr * dr;
                float b = (float)qn * dn;
                md_lr = std::max(md_lr, (double)std::fabs(a - b));
            }
            // Compare hc_up_mix_quant_prefill_f16xn_sm75 vs exact IMMA sm75_prefill_matmul (t_ref>=64) + host mix
            cudaMemsetAsync(pf_mixed_, 0, (size_t)t_chk * D * 4, s_);
            hc_up_mix_quant_prefill_f16xn_sm75(lw.hc_ffn.up, pf_act_lr_, pf_xn_h_, pf_mixed_, &pf_act_d_, t_chk, D, HC, s_, false);
            std::vector<float> mix_new((size_t)t_chk * D);
            cudaMemcpyAsync(mix_new.data(), pf_mixed_, mix_new.size() * 4, cudaMemcpyDeviceToHost, s_);
            sm75_prefill_matmul(lw.hc_ffn.up, pf_act_lr_, nullptr, pf_gdn_qkv_, t_ref, s_);
            std::vector<float> up_ref((size_t)t_chk * HD);
            std::vector<uint16_t> xn_h((size_t)t_chk * HD);
            cudaMemcpyAsync(up_ref.data(), pf_gdn_qkv_, up_ref.size() * 4, cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(xn_h.data(), pf_xn_h_, xn_h.size() * 2, cudaMemcpyDeviceToHost, s_);
            cudaStreamSynchronize(s_);
            auto h2f = [](uint16_t h) -> float {
                uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
                uint32_t f = (e == 0) ? (m ? 0 : s) : (s | ((e + 112) << 23) | (m << 13));
                float r; std::memcpy(&r, &f, 4); return r;
            };
            double md_mix = 0.0;
            for (int t = 0; t < t_chk; ++t) for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int c = 0; c < 4; ++c) {
                    size_t idx = (size_t)t * HD + (size_t)c * D + d;
                    float g = up_ref[idx];
                    acc += h2f(xn_h[idx]) * (1.0f / (1.0f + std::exp(-g)));
                }
                md_mix = std::max(md_mix, (double)std::fabs(0.25f * acc - mix_new[(size_t)t * D + d]));
            }
            std::fprintf(stderr, "[selftest] C8 HC_PF T=%d: inj_diff=%.3e lr_diff=%.3e (q_diff=%d d_diff=%.2e) mix_diff=%.3e\n",
                         t_chk, md_inj, md_lr, max_qi_diff, md_lrd, md_mix);
            const bool lr_ok = (md_lr <= 1e-2) || (max_qi_diff <= 1 && md_lrd <= 1e-4);
            if (md_inj > 1e-2 || !lr_ok || md_mix > 1e-2) all_ok = false;
        }
        op_embed_broadcast_norm_quant_f16xn(pf_x0_, pf_R_, lw.hc_ffn.d_norm, pf_xn_h_, pf_act_hd_, Tpf, D, EPS, s_);
        sm75_prefill_matmul(lw.hc_ffn.down_inj, pf_act_hd_, nullptr, pf_down_inj_, Tpf, s_);
        op_hc_down_silu_quant(pf_down_inj_, pf_inj_, true, pf_act_lr_, Tpf, LR, HC, 1, s_);
        hc_up_mix_quant_prefill_f16xn_sm75(lw.hc_ffn.up, pf_act_lr_, pf_xn_h_, pf_mixed_, &pf_act_d_, Tpf, D, HC, s_, lw.fwht_gu);
        router_topk_prefill_sm75(lw.router_sh, pf_mixed_, pf_rlogits_, pf_topk_ids_, pf_topk_w_, pf_sh_gate_,
                                 pf_moe_plan_, Tpf, N_EXP, active_k, s_, cfg_.moe_drop_w);
        cudaStreamSynchronize(s_);
        const int mg = std::min(Tpf * active_k, N_EXP);
        const size_t n_pairs = (size_t)Tpf * active_k;

        // TEST 6: MoE_GU Prefill (64r HMMA vs 128r Zero-smW IMMA vs exact DP4A FP32 ref!)
        std::vector<int8_t>  q_m[3];
        std::vector<float2>  ds_m[3];
        double ms40[2] = {};
        for (int md = 0; md < 3; ++md) {
            cudaMemsetAsync(pf_moe_plan_.dn_x_dp, 0, n_pairs * I_MOE, s_);
            cudaMemsetAsync(pf_moe_plan_.dn_x_ds, 0, n_pairs * (I_MOE >> 5) * sizeof(float2), s_);
            moe_grouped_gu_prefill_v2_test(lw.d_exp_gu_slab, lw.exp_gu_stride, pf_act_d_, pf_moe_plan_,
                                           Tpf, mg, I_MOE, D, s_, md, lw.exp_gu_fmt,
                                           lw.d_exp_gu_off, lw.d_exp_gu_fmt, lw.fwht_dn);
            q_m[md].resize(n_pairs * I_MOE);
            ds_m[md].resize(n_pairs * (I_MOE >> 5));
            cudaMemcpyAsync(q_m[md].data(), pf_moe_plan_.dn_x_dp, q_m[md].size(), cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(ds_m[md].data(), pf_moe_plan_.dn_x_ds, ds_m[md].size() * sizeof(float2), cudaMemcpyDeviceToHost, s_);
            cudaStreamSynchronize(s_);
            if (md < 2) {
                double us = bench_us([&]() {
                    moe_grouped_gu_prefill_v2_test(lw.d_exp_gu_slab, lw.exp_gu_stride, pf_act_d_, pf_moe_plan_,
                                                   Tpf, mg, I_MOE, D, s_, md, lw.exp_gu_fmt,
                                                   lw.d_exp_gu_off, lw.d_exp_gu_fmt, lw.fwht_dn);
                }, 15);
                ms40[md] = us * 0.040;
            }
        }
        auto cmp_deq_pair = [&](int a, int b) -> double {
            double s2 = 0.0, ref2 = 0.0;
            const size_t nb = n_pairs * (I_MOE >> 5);
            for (size_t i = 0; i < nb; ++i) {
                const float d0 = ds_m[a][i].x, d1 = ds_m[b][i].x;
                const int8_t* p0 = &q_m[a][i * 32];
                const int8_t* p1 = &q_m[b][i * 32];
                for (int k = 0; k < 32; ++k) {
                    const float v0 = (float)p0[k] * d0;
                    const float v1 = (float)p1[k] * d1;
                    const float df = v0 - v1;
                    s2 += (double)df * df;
                    ref2 += (double)v0 * v0;
                }
            }
            return std::sqrt(s2 / std::max(ref2, 1e-12));
        };
        const double r_hmma_vs_dp = cmp_deq_pair(2, 0);
        const double r_imma_vs_dp = cmp_deq_pair(2, 1);
        const bool gok = (r_imma_vs_dp < 1e-4);
        if (!gok) all_ok = false;
        std::fprintf(stderr, "  [MoE_GU_PF T=%d] %s | vsDP4A(64h/128i)=%.2e/%.2e | 40x: hmma=%.2f | 128imma=%.2f (%+.2f ms)\n",
                     Tpf, gok ? "PASS" : "FAIL", r_hmma_vs_dp, r_imma_vs_dp,
                     ms40[0], ms40[1], ms40[1] - ms40[0]);

        // TEST 7: MoE_DN Prefill (128r HMMA vs 128r Zero-smW IMMA vs exact DP4A FP32!)
        {
            const size_t dn_elems = n_pairs * D;
            float* d_dn_ref = nullptr;
            cudaMalloc(&d_dn_ref, dn_elems * sizeof(float));
            MoeGroupPlan dp_plan = pf_moe_plan_;
            dp_plan.dn_out = d_dn_ref;
            dp_plan.dn_out_h = nullptr;
            cudaMemsetAsync(d_dn_ref, 0, dn_elems * sizeof(float), s_);
            moe_grouped_dn_prefill_v2_test(lw.d_exp_dn_slab, lw.exp_dn_stride, dp_plan,
                                           Tpf, mg, I_MOE, D, s_, 2, active_k, lw.exp_dn_fmt,
                                           lw.d_exp_dn_off, lw.d_exp_dn_fmt);
            std::vector<float> h_ref(dn_elems);
            cudaMemcpyAsync(h_ref.data(), d_dn_ref, dn_elems * sizeof(float), cudaMemcpyDeviceToHost, s_);
            cudaStreamSynchronize(s_);
            cudaFree(d_dn_ref);

            double dn_ms40[2] = {};
            double dn_rmse[2] = {};
            std::vector<uint16_t> h_h16(dn_elems);
            for (int md = 0; md < 2; ++md) {
                cudaMemsetAsync(pf_moe_plan_.dn_out_h, 0, dn_elems * sizeof(half), s_);
                moe_grouped_dn_prefill_v2_test(lw.d_exp_dn_slab, lw.exp_dn_stride, pf_moe_plan_,
                                               Tpf, mg, I_MOE, D, s_, md, active_k, lw.exp_dn_fmt,
                                               lw.d_exp_dn_off, lw.d_exp_dn_fmt);
                cudaMemcpyAsync(h_h16.data(), pf_moe_plan_.dn_out_h, dn_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, s_);
                cudaStreamSynchronize(s_);
                double s2 = 0.0, ref2 = 0.0;
                for (size_t i = 0; i < dn_elems; ++i) {
                    const float vr = h_ref[i];
                    const float vh = __half2float(*reinterpret_cast<const half*>(&h_h16[i]));
                    const float df = vr - vh;
                    s2 += (double)df * df;
                    ref2 += (double)vr * vr;
                }
                dn_rmse[md] = std::sqrt(s2 / std::max(ref2, 1e-12));
                double us = bench_us([&]() {
                    moe_grouped_dn_prefill_v2_test(lw.d_exp_dn_slab, lw.exp_dn_stride, pf_moe_plan_,
                                                   Tpf, mg, I_MOE, D, s_, md, active_k, lw.exp_dn_fmt,
                                                   lw.d_exp_dn_off, lw.d_exp_dn_fmt);
                }, 15);
                dn_ms40[md] = us * 0.040;
            }
            const bool dok = (dn_rmse[1] < 1e-3);
            if (!dok) all_ok = false;
            std::fprintf(stderr, "  [MoE_DN_PF T=%d] %s | vsDP4A(hmma/imma)=%.2e/%.2e | 40x: hmma=%.2f | 128imma=%.2f (%+.2f ms)\n",
                         Tpf, dok ? "PASS" : "FAIL", dn_rmse[0], dn_rmse[1],
                         dn_ms40[0], dn_ms40[1], dn_ms40[1] - dn_ms40[0]);
        }

        // TEST 8: Dense Prefill (V13 64x128 HMMA vs Production 128x64 Zero-smW IMMA t-fast!)
        {
            struct DenseCase { const char* name; const Sm75Matrix* W; float* dst; int T; int mult; };
            const LayerWeights& qlw = layers_[3];
            const DenseCase dcases[4] = {
                {"GDN_qkvz", &lw.gdn_qkvz,         pf_gdn_qkvz_, pf_sub_T_, 60},
                {"QSA_qkv ", &qlw.qsa_qkv,         pf_qsa_qkv_,  Tpf,       10},
                {"ShExp_gu", &lw.shexp_gu,         pf_sh_gu_,    Tpf,       40},
                {"GDN_qkvL", &layers_[0].gdn_qkvz, pf_gdn_qkvz_, pf_sub_T_, 60},
            };
            for (int ci = 0; ci < 4; ++ci) {
                const auto& dc = dcases[ci];
                const size_t n_el = (size_t)dc.T * dc.W->M;
                std::vector<float> y_m[2];
                double ms_tot[2] = {};
                for (int md = 0; md < 2; ++md) {
                    sm75_prefill_matmul_v2_test(*dc.W, pf_act_d_, nullptr, dc.dst, dc.T, s_, md);
                    y_m[md].resize(n_el);
                    cudaMemcpyAsync(y_m[md].data(), dc.dst, n_el * sizeof(float), cudaMemcpyDeviceToHost, s_);
                    cudaStreamSynchronize(s_);
                    double us = bench_us([&]() {
                        sm75_prefill_matmul_v2_test(*dc.W, pf_act_d_, nullptr, dc.dst, dc.T, s_, md);
                    }, 15);
                    ms_tot[md] = us * 0.001 * dc.mult;
                }
                double s2_01 = 0.0, ref2 = 0.0;
                for (size_t i = 0; i < n_el; ++i) {
                    const float df01 = y_m[0][i] - y_m[1][i];
                    s2_01 += (double)df01 * df01;
                    ref2  += (double)y_m[1][i] * y_m[1][i];
                }
                const double r01 = std::sqrt(s2_01 / std::max(ref2, 1e-12));
                const bool ok = (r01 < 1e-2);
                if (!ok) all_ok = false;
                std::fprintf(stderr, "  [Dense_%s fmt=%d T=%-4d] %s | vsHMMA=%.2e | %dx: hmma=%.2f | imma_tf=%.2f (%+.2f ms)\n",
                             dc.name, (int)dc.W->fmt, dc.T, ok ? "PASS" : "FAIL", r01, dc.mult,
                             ms_tot[0], ms_tot[1], ms_tot[1] - ms_tot[0]);
            }
        }

        // TEST 9: v16 Pillar III-C Q8_SB256 + INT32 IMAD Exact Algebraic Parity & Speedup (128x48 Dense + 128r MoE_GU)
        {
            op_quant_f32_sb256(pf_mixed_, pf_act_d_, Tpf, D, lw.fwht_gu, s_);
            // 9a. Dense GDN_qkvz: SB256 IMAD (128x48, 2 CTAs/SM, 816=17x48 exact!) vs Q8_32 IMMA (128x64)
            {
                const Sm75Matrix& W = lw.gdn_qkvz;
                const int Td = pf_sub_T_;
                const size_t n_el = (size_t)Td * W.M;
                QuantAct qa_ref = pf_act_d_; qa_ref.is_sb256 = false;
                QuantAct qa_sb  = pf_act_d_; qa_sb.is_sb256  = true;
                std::vector<float> y_ref(n_el), y_48(n_el);
                sm75_prefill_matmul(W, qa_ref, nullptr, pf_gdn_qkvz_, Td, s_);
                cudaMemcpyAsync(y_ref.data(), pf_gdn_qkvz_, n_el * 4, cudaMemcpyDeviceToHost, s_);
                sm75_prefill_matmul(W, qa_sb,  nullptr, pf_gdn_qkvz_, Td, s_);
                cudaMemcpyAsync(y_48.data(),  pf_gdn_qkvz_, n_el * 4, cudaMemcpyDeviceToHost, s_);
                cudaStreamSynchronize(s_);
                double s2_48 = 0.0, r2 = 0.0;
                for (size_t i = 0; i < n_el; ++i) {
                    double d48 = y_ref[i] - y_48[i]; s2_48 += d48 * d48;
                    r2 += (double)y_ref[i] * y_ref[i];
                }
                const double r48 = std::sqrt(s2_48 / std::max(r2, 1e-12));
                const double ms_ref = bench_us([&]() { sm75_prefill_matmul(W, qa_ref, nullptr, pf_gdn_qkvz_, Td, s_); }, 15) * 0.030;
                const double ms_48  = bench_us([&]() { sm75_prefill_matmul(W, qa_sb,  nullptr, pf_gdn_qkvz_, Td, s_); }, 15) * 0.030;
                const bool ok = (r48 < 1e-4);
                if (!ok) all_ok = false;
                std::fprintf(stderr, "  [SB256_GDN_qkvz fmt=%d T=%d] %s | rmse=%.2e | 30x: q832=%.2f | sb48=%.2f (%+.2f ms)\n",
                             (int)W.fmt, Td, ok ? "PASS" : "FAIL", r48, ms_ref, ms_48, ms_48 - ms_ref);
            }
            // Rebuild pf_moe_plan_ (unioned with pf_gdn_qkvz_!)
            router_topk_prefill_sm75(lw.router_sh, pf_mixed_, pf_rlogits_, pf_topk_ids_, pf_topk_w_, pf_sh_gate_,
                                     pf_moe_plan_, Tpf, N_EXP, active_k, s_, cfg_.moe_drop_w);
            // 9b. MoE_GU: SB256 IMAD (128r_sb256) vs Q8_32 IMMA (128r) on IDENTICAL Q8_SB256 input!
            {
                QuantAct qa_ref = pf_act_d_; qa_ref.is_sb256 = false;
                QuantAct qa_sb  = pf_act_d_; qa_sb.is_sb256  = true;
                std::vector<int8_t> q0(n_pairs * I_MOE), q1(n_pairs * I_MOE);
                std::vector<float2> d0(n_pairs * (I_MOE >> 5)), d1(n_pairs * (I_MOE >> 5));
                moe_grouped_gu_swiglu_quant_prefill(lw.d_exp_gu_slab, lw.exp_gu_stride, qa_ref, pf_moe_plan_, Tpf, mg, I_MOE, D, s_, lw.exp_gu_fmt, lw.d_exp_gu_off, lw.d_exp_gu_fmt, lw.fwht_dn);
                cudaMemcpyAsync(q0.data(), pf_moe_plan_.dn_x_dp, q0.size(), cudaMemcpyDeviceToHost, s_);
                cudaMemcpyAsync(d0.data(), pf_moe_plan_.dn_x_ds, d0.size() * sizeof(float2), cudaMemcpyDeviceToHost, s_);
                moe_grouped_gu_swiglu_quant_prefill(lw.d_exp_gu_slab, lw.exp_gu_stride, qa_sb,  pf_moe_plan_, Tpf, mg, I_MOE, D, s_, lw.exp_gu_fmt, lw.d_exp_gu_off, lw.d_exp_gu_fmt, lw.fwht_dn);
                cudaMemcpyAsync(q1.data(), pf_moe_plan_.dn_x_dp, q1.size(), cudaMemcpyDeviceToHost, s_);
                cudaMemcpyAsync(d1.data(), pf_moe_plan_.dn_x_ds, d1.size() * sizeof(float2), cudaMemcpyDeviceToHost, s_);
                cudaStreamSynchronize(s_);
                double s2 = 0.0, r2 = 0.0;
                for (size_t i = 0; i < d0.size(); ++i) {
                    for (int k = 0; k < 32; ++k) {
                        double v0 = (double)q0[i * 32 + k] * d0[i].x;
                        double v1 = (double)q1[i * 32 + k] * d1[i].x;
                        double df = v0 - v1; s2 += df * df; r2 += v0 * v0;
                    }
                }
                const double rmse = std::sqrt(s2 / std::max(r2, 1e-12));
                const double ms_ref = bench_us([&]() { moe_grouped_gu_swiglu_quant_prefill(lw.d_exp_gu_slab, lw.exp_gu_stride, qa_ref, pf_moe_plan_, Tpf, mg, I_MOE, D, s_, lw.exp_gu_fmt, lw.d_exp_gu_off, lw.d_exp_gu_fmt, lw.fwht_dn); }, 15) * 0.040;
                const double ms_sb  = bench_us([&]() { moe_grouped_gu_swiglu_quant_prefill(lw.d_exp_gu_slab, lw.exp_gu_stride, qa_sb,  pf_moe_plan_, Tpf, mg, I_MOE, D, s_, lw.exp_gu_fmt, lw.d_exp_gu_off, lw.d_exp_gu_fmt, lw.fwht_dn); }, 15) * 0.040;
                const bool ok = (rmse < 1e-4);
                if (!ok) all_ok = false;
                std::fprintf(stderr, "  [SB256_MoE_GU fmt=%d T=%d] %s | rmse=%.2e | 40x: q832=%.2f | sb256=%.2f (%+.2f ms)\n",
                             (int)lw.exp_gu_fmt, Tpf, ok ? "PASS" : "FAIL", rmse, ms_ref, ms_sb, ms_sb - ms_ref);
            }
            // 10. v17 Pillar II: Fused 256-col x 24-tok Carveout-Free HC_up + HC_mix + Q8_SB256 exactness & 80x speedup!
            {
                const size_t n_mix = (size_t)Tpf * D;
                const size_t n_ds  = (size_t)Tpf * (D >> 5);
                std::vector<float>   m0(n_mix), m1(n_mix);
                std::vector<int8_t>  q0(n_mix), q1(n_mix);
                std::vector<float2>  d0(n_ds),  d1(n_ds);
                std::vector<int16_t> s0(n_ds),  s1(n_ds);
                hc_up_mix_quant_prefill_f16xn_sm75(lw.hc_ffn.up, pf_act_lr_, pf_xn_h_, pf_mixed_, nullptr, Tpf, D, HC, s_, false);
                op_quant_f32_sb256(pf_mixed_, pf_act_d_, Tpf, D, lw.fwht_gu, s_);
                cudaMemcpyAsync(m0.data(), pf_mixed_,      n_mix * 4, cudaMemcpyDeviceToHost, s_);
                cudaMemcpyAsync(q0.data(), pf_act_d_.q_dp, n_mix,     cudaMemcpyDeviceToHost, s_);
                cudaMemcpyAsync(d0.data(), pf_act_d_.ds,   n_ds * 8,  cudaMemcpyDeviceToHost, s_);
                cudaMemcpyAsync(s0.data(), pf_act_d_.q_s16,n_ds * 2,  cudaMemcpyDeviceToHost, s_);
                hc_up_mix_sb256_prefill_f16xn_sm75(lw.hc_ffn.up, pf_act_lr_, pf_xn_h_, pf_mixed_, pf_act_d_, Tpf, D, HC, s_, lw.fwht_gu);
                cudaMemcpyAsync(m1.data(), pf_mixed_,      n_mix * 4, cudaMemcpyDeviceToHost, s_);
                cudaMemcpyAsync(q1.data(), pf_act_d_.q_dp, n_mix,     cudaMemcpyDeviceToHost, s_);
                cudaMemcpyAsync(d1.data(), pf_act_d_.ds,   n_ds * 8,  cudaMemcpyDeviceToHost, s_);
                cudaMemcpyAsync(s1.data(), pf_act_d_.q_s16,n_ds * 2,  cudaMemcpyDeviceToHost, s_);
                cudaStreamSynchronize(s_);
                float max_dm = 0.0f;
                int q_diff = 0, s_diff = 0;
                for (size_t i = 0; i < n_mix; ++i) {
                    max_dm = std::max(max_dm, std::fabs(m0[i] - m1[i]));
                    if (q0[i] != q1[i]) q_diff++;
                }
                for (size_t i = 0; i < n_ds; ++i) if (s0[i] != s1[i]) s_diff++;
                const double ms_old = bench_us([&]() {
                    hc_up_mix_quant_prefill_f16xn_sm75(lw.hc_ffn.up, pf_act_lr_, pf_xn_h_, pf_mixed_, nullptr, Tpf, D, HC, s_, false);
                    op_quant_f32_sb256(pf_mixed_, pf_act_d_, Tpf, D, lw.fwht_gu, s_);
                }, 20) * 0.080;
                const double ms_new = bench_us([&]() {
                    hc_up_mix_sb256_prefill_f16xn_sm75(lw.hc_ffn.up, pf_act_lr_, pf_xn_h_, pf_mixed_, pf_act_d_, Tpf, D, HC, s_, lw.fwht_gu);
                }, 20) * 0.080;
                const double ms_nw = bench_us([&]() {
                    hc_up_mix_sb256_prefill_f16xn_sm75(lw.hc_ffn.up, pf_act_lr_, pf_xn_h_, nullptr, pf_act_d_, Tpf, D, HC, s_, lw.fwht_gu);
                }, 20) * 0.080;
                const bool ok = (max_dm < 1e-5f && q_diff <= 16 && s_diff <= 16);
                if (!ok) all_ok = false;
                std::fprintf(stderr, "  [V17_HC_UP_SB256 fmt=%d T=%d] %s | max_dm=%.2e qd=%d sd=%d | 80x: old=%.2f | fused=%.2f (%+.2f ms) | nomix=%.2f\n",
                             (int)lw.hc_ffn.up.fmt, Tpf, ok ? "PASS" : "FAIL", max_dm, q_diff, s_diff, ms_old, ms_new, ms_new - ms_old, ms_nw);
            }
            pf_act_d_.is_sb256 = false;
        }
    }

    reset();
    std::fprintf(stderr, "=== [selftest] OVERALL: %s ===\n", all_ok ? "ALL PASS" : "FAILED");
    return all_ok;
}

bool Qwen4Sm75Engine::imat_cal_begin(std::string& err) {
    if (!d_cal_h_gu_) {
        CK_RET(cudaMalloc(&d_cal_h_gu_,     (size_t)L * D     * sizeof(float)),    "cal_h_gu");
        CK_RET(cudaMalloc(&d_cal_h_dn_,     (size_t)L * I_MOE * sizeof(float)),    "cal_h_dn");
        CK_RET(cudaMalloc(&d_cal_exp_freq_, (size_t)L * N_EXP * sizeof(uint64_t)), "cal_exp_freq");
        CK_RET(cudaMalloc(&d_cal_exp_wsum_, (size_t)L * N_EXP * sizeof(double)),   "cal_exp_wsum");
    }
    CK_RET(cudaMemset(d_cal_h_gu_,     0, (size_t)L * D     * sizeof(float)),    "zero cal_h_gu");
    CK_RET(cudaMemset(d_cal_h_dn_,     0, (size_t)L * I_MOE * sizeof(float)),    "zero cal_h_dn");
    CK_RET(cudaMemset(d_cal_exp_freq_, 0, (size_t)L * N_EXP * sizeof(uint64_t)), "zero cal_exp_freq");
    CK_RET(cudaMemset(d_cal_exp_wsum_, 0, (size_t)L * N_EXP * sizeof(double)),   "zero cal_exp_wsum");
    imat_cal_tokens_ = 0;
    imat_cal_active_ = true;
    return true;
}

bool Qwen4Sm75Engine::imat_cal_save(const std::string& path, std::string& err) {
    if (!d_cal_h_gu_ || imat_cal_tokens_ == 0) {
        err = "No calibration data collected";
        return false;
    }
    cudaStreamSynchronize(s_);
    ImatrixData out{};
    out.magic    = ImatrixData::kMagic;
    out.version  = 1;
    out.n_tokens = imat_cal_tokens_;
    CK_RET(cudaMemcpy(out.h_gu,     d_cal_h_gu_,     sizeof(out.h_gu),     cudaMemcpyDeviceToHost), "D2H cal_h_gu");
    CK_RET(cudaMemcpy(out.h_dn,     d_cal_h_dn_,     sizeof(out.h_dn),     cudaMemcpyDeviceToHost), "D2H cal_h_dn");
    CK_RET(cudaMemcpy(out.exp_freq, d_cal_exp_freq_, sizeof(out.exp_freq), cudaMemcpyDeviceToHost), "D2H cal_exp_freq");
    CK_RET(cudaMemcpy(out.exp_wsum, d_cal_exp_wsum_, sizeof(out.exp_wsum), cudaMemcpyDeviceToHost), "D2H cal_exp_wsum");
    imat_cal_active_ = false;

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { err = "Cannot open imatrix output: " + path; return false; }
    bool ok = (std::fwrite(&out, sizeof(out), 1, f) == 1);
    std::fclose(f);
    if (!ok) { err = "Write failed: " + path; return false; }

    // Print diagnostic summary: Top-30% & Top-50% routed weight mass + Hessian channel dynamic range!
    double avg_top30 = 0.0, avg_top50 = 0.0;
    double avg_gu_ratio = 0.0, avg_dn_ratio = 0.0;
    for (int l = 4; l <= 35; ++l) {
        double w[N_EXP], wtot = 0.0;
        for (int e = 0; e < N_EXP; ++e) { w[e] = out.exp_wsum[l][e]; wtot += w[e]; }
        std::sort(w, w + N_EXP, std::greater<double>());
        double s30 = 0.0, s50 = 0.0;
        for (int i = 0; i < 77;  ++i) s30 += w[i];
        for (int i = 0; i < 128; ++i) s50 += w[i];
        if (wtot > 0.0) { avg_top30 += s30 / wtot; avg_top50 += s50 / wtot; }

        float gmn = 1e30f, gmx = 0.0f;
        for (int k = 0; k < D; ++k) { if (out.h_gu[l][k] > 0.f && out.h_gu[l][k] < gmn) gmn = out.h_gu[l][k]; if (out.h_gu[l][k] > gmx) gmx = out.h_gu[l][k]; }
        float dmn = 1e30f, dmx = 0.0f;
        for (int k = 0; k < I_MOE; ++k) { if (out.h_dn[l][k] > 0.f && out.h_dn[l][k] < dmn) dmn = out.h_dn[l][k]; if (out.h_dn[l][k] > dmx) dmx = out.h_dn[l][k]; }
        avg_gu_ratio += (double)gmx / std::max((double)gmn, 1e-12);
        avg_dn_ratio += (double)dmx / std::max((double)dmn, 1e-12);
    }
    std::fprintf(stderr,
        "[qwen4-sm75] Saved imatrix: %s (%llu tokens, %.2f KiB) | mid-32 Top-30%% exp mass=%.1f%%, Top-50%%=%.1f%% | avg H max/min: GU=%.0fx, DN=%.0fx\n",
        path.c_str(), (unsigned long long)out.n_tokens, sizeof(out) / 1024.0,
        100.0 * avg_top30 / 32.0, 100.0 * avg_top50 / 32.0,
        avg_gu_ratio / 32.0, avg_dn_ratio / 32.0);
    return true;
}

bool Qwen4Sm75Engine::eval_ppl(const int32_t* tokens, int n_tokens, double& out_ppl, double& out_mean_nll, double* out_ms) {
    if (n_tokens < 2 || n_tokens > cfg_.max_ctx) return false;
    reset();
    CpuColdMoeEngine::StepGuard cpu_guard(cpu_moe_);
    CpuColdMoeEngine::PrefillGuard cpu_pf_guard(cpu_moe_);
    auto t0 = std::chrono::steady_clock::now();

    // v16 Pillar III-C: Fast Exact Prefill-Path 7.2K NLL Evaluator (QWEN4_EVAL_PREFILL=1 -> evaluates ALL tokens via Prefill chunks in ~3s!)
    const char* ev_pf = std::getenv("QWEN4_EVAL_PREFILL");
    if (ev_pf && ev_pf[0] == '1') {
        const int n_eval = n_tokens - 1;
        const bool use_big = (cfg_.prefill_chunk > 16) && ensure_prefill_slab();
        const int max_ch = use_big ? pf_cap_T_ : std::min(cfg_.prefill_chunk, MAX_T);
        constexpr int kLogBatch = 16;
        float* d_log = nullptr; int32_t* d_tgt = nullptr; float* d_nll = nullptr;
        if (cudaMalloc(&d_log, (size_t)kLogBatch * V * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&d_tgt, (size_t)kLogBatch * sizeof(int32_t)) != cudaSuccess) { cudaFree(d_log); return false; }
        if (cudaMalloc(&d_nll, (size_t)kLogBatch * sizeof(float)) != cudaSuccess) { cudaFree(d_tgt); cudaFree(d_log); return false; }
        double sum_nll = 0.0;
        int done = 0;
        while (done < n_eval) {
            const int chunk = std::min(max_ch, n_eval - done);
            if (use_big) {
                embed_ram_.gather(tokens + done, chunk, h_pf_x0_pin_[0]);
                if (!cfg_.ple_gguf.empty()) ple_ram_.gather(tokens + done, chunk, ple_ctx_, h_pf_ple_pin_[0]);
                h_meta_pin_[0] = pos_;
                h_meta_pin_[1] = pos_ + pf_sub_T_;
                h_meta_pin_[2] = pos_ + 2 * pf_sub_T_;
                h_meta_pin_[3] = pos_ + 3 * pf_sub_T_;
                cudaMemcpyAsync(d_pos0_, h_meta_pin_, 16, cudaMemcpyHostToDevice, s_);
                cudaMemcpyAsync(pf_x0_, h_pf_x0_pin_[0], (size_t)chunk * D * 4, cudaMemcpyHostToDevice, s_);
                if (!cfg_.ple_gguf.empty()) cudaMemcpyAsync(pf_ple_emb_, h_pf_ple_pin_[0], (size_t)chunk * D * 4, cudaMemcpyHostToDevice, s_);
                record_prefill_chunk(chunk, false, s_, pos_, false, -1);
            } else {
                embed_ram_.gather(tokens + done, chunk, h_x0_pin_);
                if (!cfg_.ple_gguf.empty()) ple_ram_.gather(tokens + done, chunk, ple_ctx_, h_ple_pin_);
                h_meta_pin_[0] = pos_;
                cudaMemcpyAsync(d_pos0_, h_meta_pin_, 4, cudaMemcpyHostToDevice, s_);
                cudaMemcpyAsync(d_x0_, h_x0_pin_, (size_t)chunk * D * 4, cudaMemcpyHostToDevice, s_);
                if (!cfg_.ple_gguf.empty()) cudaMemcpyAsync(d_ple_emb_, h_ple_pin_, (size_t)chunk * D * 4, cudaMemcpyHostToDevice, s_);
                record_forward(chunk, true, false, false, s_, 0, false, false);
            }
            for (int off = 0; off < chunk; off += kLogBatch) {
                const int b = std::min(kLogBatch, chunk - off);
                const float* r_ptr = (use_big ? pf_R_ : d_R_) + (size_t)off * HD;
                op_hc_norm_quant(r_ptr, out_hc_.d_norm, d_xn_, act_hd_, b, D, EPS, s_);
                hc_down_silu_quant_v4_sm75(out_hc_.down_inj, act_hd_, nullptr, act_lr_, d_split_, d_bar_state_, b, s_);
                hc_up_mix_quant_sm75(out_hc_.up, act_lr_, d_xn_, d_mixed_, &act_d_, b, D, HC, s_);
                sm75_matmul(lm_head_, act_d_, nullptr, d_log, b, d_split_, s_);
                cudaMemcpyAsync(d_tgt, tokens + done + off + 1, (size_t)b * sizeof(int32_t), cudaMemcpyHostToDevice, s_);
                op_eval_nll_rows(d_log, d_tgt, d_nll, b, V, s_);
                float h_nlls[kLogBatch] = {};
                cudaMemcpyAsync(h_nlls, d_nll, (size_t)b * sizeof(float), cudaMemcpyDeviceToHost, s_);
                cudaStreamSynchronize(s_);
                for (int i = 0; i < b; ++i) sum_nll += (double)h_nlls[i];
            }
            for (int i = 0; i < chunk; ++i) { ple_ctx_[0] = ple_ctx_[1]; ple_ctx_[1] = tokens[done + i]; }
            pos_ += chunk;
            done += chunk;
        }
        cudaFree(d_nll); cudaFree(d_tgt); cudaFree(d_log);
        out_mean_nll = sum_nll / (double)n_eval;
        out_ppl = std::exp(out_mean_nll);
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    float* d_log = nullptr;
    int32_t* d_tgt = nullptr;
    float* d_nll = nullptr;
    if (cudaMalloc(&d_log, (size_t)V * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&d_tgt, sizeof(int32_t)) != cudaSuccess) { cudaFree(d_log); return false; }
    if (cudaMalloc(&d_nll, sizeof(float)) != cudaSuccess) { cudaFree(d_tgt); cudaFree(d_log); return false; }

    // Capture a single T=1 full-logits+NLL CUDA Graph -> 2,000-token exact PPL in ~13s!
    cudaGraph_t g_ppl = nullptr;
    cudaGraphExec_t ge_ppl = nullptr;
    bool use_g = cfg_.use_graphs;
    if (use_g) {
        if (cudaStreamBeginCapture(s_, cudaStreamCaptureModeGlobal) == cudaSuccess) {
            record_forward(1, true, false, false, s_);
            op_hc_norm_quant(d_R_, out_hc_.d_norm, d_xn_, act_hd_, 1, D, EPS, s_);
            hc_down_silu_quant_v4_sm75(out_hc_.down_inj, act_hd_, nullptr, act_lr_, d_split_, d_bar_state_, 1, s_);
            hc_up_mix_quant_sm75(out_hc_.up, act_lr_, d_xn_, d_mixed_, &act_d_, 1, D, HC, s_);
            sm75_matmul(lm_head_, act_d_, nullptr, d_log, 1, d_split_, s_);
            op_eval_nll_rows(d_log, d_tgt, d_nll, 1, V, s_);
            if (cudaStreamEndCapture(s_, &g_ppl) == cudaSuccess && g_ppl) {
                if (cudaGraphInstantiate(&ge_ppl, g_ppl, nullptr, nullptr, 0) != cudaSuccess) ge_ppl = nullptr;
                cudaGraphDestroy(g_ppl);
            }
        }
        if (!ge_ppl) use_g = false;
    }

    double sum_nll = 0.0;
    const int n_eval = n_tokens - 1;
    for (int i = 0; i < n_eval; ++i) {
        const int32_t tok = tokens[i];
        const int32_t tgt = tokens[i + 1];
        embed_ram_.gather(&tok, 1, h_x0_pin_);
        if (!cfg_.ple_gguf.empty()) ple_ram_.gather(&tok, 1, ple_ctx_, h_ple_pin_);
        h_meta_pin_[0] = pos_;
        h_meta_pin_[1] = tgt;
        cudaMemcpyAsync(d_pos0_, h_meta_pin_ + 0, 4, cudaMemcpyHostToDevice, s_);
        cudaMemcpyAsync(d_tgt,   h_meta_pin_ + 1, 4, cudaMemcpyHostToDevice, s_);
        cudaMemcpyAsync(d_x0_, h_x0_pin_, D * 4, cudaMemcpyHostToDevice, s_);
        if (!cfg_.ple_gguf.empty()) cudaMemcpyAsync(d_ple_emb_, h_ple_pin_, D * 4, cudaMemcpyHostToDevice, s_);
        static constexpr int kTieredSyncPos = (TieredKvManager::kSinkBlks + TieredKvManager::kLocalRing) * 64 - 32;
        const bool need_tiered_res = tiered_kv_.is_ready() && (pos_ >= kTieredSyncPos) && ((pos_ >> 4) != tiered_last_page_);
        if (use_g && !need_tiered_res) {
            cudaGraphLaunch(ge_ppl, s_);
        } else {
            record_forward(1, true, false, false, s_, 0, true, need_tiered_res);
            if (need_tiered_res) tiered_last_page_ = pos_ >> 4;
            op_hc_norm_quant(d_R_, out_hc_.d_norm, d_xn_, act_hd_, 1, D, EPS, s_);
            hc_down_silu_quant_v4_sm75(out_hc_.down_inj, act_hd_, nullptr, act_lr_, d_split_, d_bar_state_, 1, s_);
            hc_up_mix_quant_sm75(out_hc_.up, act_lr_, d_xn_, d_mixed_, &act_d_, 1, D, HC, s_);
            sm75_matmul(lm_head_, act_d_, nullptr, d_log, 1, d_split_, s_);
            op_eval_nll_rows(d_log, d_tgt, d_nll, 1, V, s_);
        }
        float h_nll = 0.0f;
        cudaMemcpyAsync(&h_nll, d_nll, sizeof(float), cudaMemcpyDeviceToHost, s_);
        cudaStreamSynchronize(s_);
        sum_nll += (double)h_nll;
        ple_ctx_[0] = ple_ctx_[1];
        ple_ctx_[1] = tok;
        pos_ += 1;
        if (tiered_kv_.is_ready() && (pos_ >> 6) > tiered_flushed_blk_) {
            tiered_kv_.flush_blocks_d2h(tiered_flushed_blk_, pos_ >> 6, s_);
            tiered_flushed_blk_ = pos_ >> 6;
        }
    }

    if (ge_ppl) cudaGraphExecDestroy(ge_ppl);
    cudaFree(d_nll);
    cudaFree(d_tgt);
    cudaFree(d_log);

    out_mean_nll = sum_nll / (double)n_eval;
    out_ppl      = std::exp(out_mean_nll);
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

size_t Qwen4Sm75Engine::estimate_snapshot_bytes(int pos_tokens) const {
    const int p = std::max(0, pos_tokens);
    const size_t gdn_st_each = (size_t)GDN_HV * GDN_S * GDN_S * (cfg_.gdn_fp16 ? 2 : 4);
    const size_t gdn_cv_each = (size_t)(2 * GDN_HK + GDN_HV) * GDN_S * 3 * sizeof(float);
    const size_t ple_b       = cfg_.ple_gguf.empty() ? 0 : ((size_t)HD * 9 * sizeof(float));
    const size_t row_data_b  = (cfg_.kv_qmode == 1) ? ((size_t)QSA_NKV * QSA_HD)
                             : ((cfg_.kv_qmode == 2) ? ((size_t)QSA_NKV * (QSA_HD / 2))
                                                     : ((size_t)QSA_NKV * QSA_HD * 2));
    const size_t row_meta_b  = (cfg_.kv_qmode == 1) ? ((size_t)QSA_NKV * (QSA_HD / 32) * 2)
                             : ((cfg_.kv_qmode == 2) ? ((size_t)QSA_NKV * (QSA_HD / 32) * 4) : 0);
    const size_t qsa_b = (size_t)N_QSA * 2 * (size_t)p * (row_data_b + row_meta_b);
    const size_t env_b = (tiered_kv_.is_ready() && d_ptr_qsa_kmin_ != nullptr)
                       ? ((size_t)N_QSA * 2 * (size_t)(p >> 6) * QSA_NKV * QSA_ENV_BLK_BYTES)
                       : 0;
    return (size_t)N_GDN * (gdn_st_each + gdn_cv_each) + ple_b + qsa_b + env_b;
}

bool Qwen4Sm75Engine::save_state_snapshot(EngineStateSnapshot& out) {
    flush_pending_commit();
    if (pos_ <= 0 || pos_ > cfg_.max_ctx) return false;

    const size_t gdn_st_each = (size_t)GDN_HV * GDN_S * GDN_S * (cfg_.gdn_fp16 ? 2 : 4);
    const size_t gdn_cv_each = (size_t)(2 * GDN_HK + GDN_HV) * GDN_S * 3 * sizeof(float);
    const size_t ple_b       = cfg_.ple_gguf.empty() ? 0 : ((size_t)HD * 9 * sizeof(float));
    const size_t row_data_b  = (cfg_.kv_qmode == 1) ? ((size_t)QSA_NKV * QSA_HD)
                             : ((cfg_.kv_qmode == 2) ? ((size_t)QSA_NKV * (QSA_HD / 2))
                                                     : ((size_t)QSA_NKV * QSA_HD * 2));
    const size_t row_meta_b  = (cfg_.kv_qmode == 1) ? ((size_t)QSA_NKV * (QSA_HD / 32) * 2)
                             : ((cfg_.kv_qmode == 2) ? ((size_t)QSA_NKV * (QSA_HD / 32) * 4) : 0);

    out.pos        = pos_;
    out.ple_ctx[0] = ple_ctx_[0];
    out.ple_ctx[1] = ple_ctx_[1];
    out.kv_qmode   = cfg_.kv_qmode;
    out.gdn_fp16   = cfg_.gdn_fp16;
    out.is_tiered  = tiered_kv_.is_ready();
    out.gdn_states.resize((size_t)N_GDN * gdn_st_each);
    out.gdn_convs.resize((size_t)N_GDN * gdn_cv_each);
    out.ple_hist.resize(ple_b);
    out.qsa_tail.clear();
    out.qsa_env.clear();

    if (out.is_tiered) {
        const int n_full_blks = pos_ >> 6;
        const int tail_toks   = pos_ & 63;
        if (n_full_blks > tiered_flushed_blk_) {
            if (!tiered_kv_.flush_blocks_d2h(tiered_flushed_blk_, n_full_blks, s_)) return false;
            tiered_flushed_blk_ = n_full_blks;
        }
        // Issue async GPU -> Host copies on s_ (GDN + PLE + K-envelope + tiny tail block)
        for (int g = 0; g < N_GDN; ++g) {
            if (cudaMemcpyAsync(out.gdn_states.data() + (size_t)g * gdn_st_each, d_gdn_states_[g], gdn_st_each, cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
            if (cudaMemcpyAsync(out.gdn_convs.data()  + (size_t)g * gdn_cv_each, d_gdn_convs_[g],  gdn_cv_each, cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
        }
        if (ple_b > 0) {
            if (cudaMemcpyAsync(out.ple_hist.data(), d_ple_hist_, ple_b, cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
        }
        if (d_ptr_qsa_kmin_ != nullptr && n_full_blks > 0) {
            const size_t env_each = (size_t)n_full_blks * QSA_NKV * QSA_ENV_BLK_BYTES;
            out.qsa_env.resize((size_t)N_QSA * 2 * env_each);
            uint8_t* edst = out.qsa_env.data();
            for (int q = 0; q < N_QSA; ++q) {
                if (cudaMemcpyAsync(edst, d_qsa_kmin_[q], env_each, cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
                edst += env_each;
                if (cudaMemcpyAsync(edst, d_qsa_kmax_[q], env_each, cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
                edst += env_each;
            }
        }
        if (tail_toks > 0) {
            const int tslot = TieredKvManager::local_slot(n_full_blks);
            const size_t t_data_n   = (size_t)tail_toks * row_data_b;
            const size_t t_meta_n   = (size_t)tail_toks * row_meta_b;
            const size_t gpu_qs_off = (size_t)tslot * TieredKvManager::kQsBlkBytes;
            const size_t gpu_mt_off = tiered_kv_.gpu_meta_off() + (size_t)tslot * TieredKvManager::kMetaBlkBytes;
            out.qsa_tail.resize((size_t)N_QSA * 2 * (t_data_n + t_meta_n));
            uint8_t* tdst = out.qsa_tail.data();
            for (int q = 0; q < N_QSA; ++q) {
                const uint8_t* kp = static_cast<const uint8_t*>(d_qsa_k_[q]);
                const uint8_t* vp = static_cast<const uint8_t*>(d_qsa_v_[q]);
                if (cudaMemcpyAsync(tdst, kp + gpu_qs_off, t_data_n, cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
                tdst += t_data_n;
                if (cudaMemcpyAsync(tdst, kp + gpu_mt_off, t_meta_n, cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
                tdst += t_meta_n;
                if (cudaMemcpyAsync(tdst, vp + gpu_qs_off, t_data_n, cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
                tdst += t_data_n;
                if (cudaMemcpyAsync(tdst, vp + gpu_mt_off, t_meta_n, cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
                tdst += t_meta_n;
            }
        }
        // Wait for any in-flight D2H block flush on s_dma_, then RAM->RAM copy completed blocks in parallel with s_!
        if (cudaStreamSynchronize(tiered_kv_.dma_stream()) != cudaSuccess) return false;
        out.qsa_kv.resize((size_t)N_QSA * (size_t)n_full_blks * TieredKvManager::kBlkTotalBytes);
        if (n_full_blks > 0 && !tiered_kv_.export_blocks_host(n_full_blks, out.qsa_kv.data())) return false;
        return (cudaStreamSynchronize(s_) == cudaSuccess);
    }

    const size_t meta_off    = qsa_kv_meta_off(cfg_.max_ctx, QSA_NKV, QSA_HD, cfg_.kv_qmode);
    const size_t data_n      = (size_t)pos_ * row_data_b;
    const size_t meta_n      = (size_t)pos_ * row_meta_b;
    out.qsa_kv.resize((size_t)N_QSA * 2 * (data_n + meta_n));

    for (int g = 0; g < N_GDN; ++g) {
        if (cudaMemcpyAsync(out.gdn_states.data() + (size_t)g * gdn_st_each, d_gdn_states_[g], gdn_st_each, cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
        if (cudaMemcpyAsync(out.gdn_convs.data()  + (size_t)g * gdn_cv_each, d_gdn_convs_[g],  gdn_cv_each, cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
    }
    if (ple_b > 0) {
        if (cudaMemcpyAsync(out.ple_hist.data(), d_ple_hist_, ple_b, cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
    }
    uint8_t* qdst = out.qsa_kv.data();
    for (int q = 0; q < N_QSA; ++q) {
        const uint8_t* kp = static_cast<const uint8_t*>(d_qsa_k_[q]);
        const uint8_t* vp = static_cast<const uint8_t*>(d_qsa_v_[q]);
        if (cudaMemcpyAsync(qdst, kp, data_n, cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
        qdst += data_n;
        if (meta_n > 0) {
            if (cudaMemcpyAsync(qdst, kp + meta_off, meta_n, cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
            qdst += meta_n;
        }
        if (cudaMemcpyAsync(qdst, vp, data_n, cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
        qdst += data_n;
        if (meta_n > 0) {
            if (cudaMemcpyAsync(qdst, vp + meta_off, meta_n, cudaMemcpyDeviceToHost, s_) != cudaSuccess) return false;
            qdst += meta_n;
        }
    }
    return (cudaStreamSynchronize(s_) == cudaSuccess);
}

bool Qwen4Sm75Engine::restore_state_snapshot(const EngineStateSnapshot& in) {
    flush_pending_commit();
    if (in.is_tiered != tiered_kv_.is_ready()) return false;
    if (in.pos <= 0 || in.pos > cfg_.max_ctx) return false;
    if (in.kv_qmode != cfg_.kv_qmode || in.gdn_fp16 != cfg_.gdn_fp16) return false;

    const size_t gdn_st_each = (size_t)GDN_HV * GDN_S * GDN_S * (cfg_.gdn_fp16 ? 2 : 4);
    const size_t gdn_cv_each = (size_t)(2 * GDN_HK + GDN_HV) * GDN_S * 3 * sizeof(float);
    const size_t ple_b       = cfg_.ple_gguf.empty() ? 0 : ((size_t)HD * 9 * sizeof(float));
    const size_t row_data_b  = (cfg_.kv_qmode == 1) ? ((size_t)QSA_NKV * QSA_HD)
                             : ((cfg_.kv_qmode == 2) ? ((size_t)QSA_NKV * (QSA_HD / 2))
                                                     : ((size_t)QSA_NKV * QSA_HD * 2));
    const size_t row_meta_b  = (cfg_.kv_qmode == 1) ? ((size_t)QSA_NKV * (QSA_HD / 32) * 2)
                             : ((cfg_.kv_qmode == 2) ? ((size_t)QSA_NKV * (QSA_HD / 32) * 4) : 0);
    if (in.gdn_states.size() != (size_t)N_GDN * gdn_st_each) return false;
    if (in.gdn_convs.size()  != (size_t)N_GDN * gdn_cv_each) return false;
    if (in.ple_hist.size()   != ple_b) return false;

    if (in.is_tiered) {
        const int n_full_blks = in.pos >> 6;
        const int tail_toks   = in.pos & 63;
        const size_t exp_kv   = (size_t)N_QSA * (size_t)n_full_blks * TieredKvManager::kBlkTotalBytes;
        const size_t t_data_n = (size_t)tail_toks * row_data_b;
        const size_t t_meta_n = (size_t)tail_toks * row_meta_b;
        const size_t exp_tail = (size_t)N_QSA * 2 * (t_data_n + t_meta_n);
        const size_t env_each = (d_ptr_qsa_kmin_ != nullptr) ? ((size_t)n_full_blks * QSA_NKV * QSA_ENV_BLK_BYTES) : 0;
        const size_t exp_env  = (size_t)N_QSA * 2 * env_each;
        if (in.qsa_kv.size()   != exp_kv)   return false;
        if (in.qsa_tail.size() != exp_tail) return false;
        if (in.qsa_env.size()  != exp_env)  return false;

        // 1. Reset tiered sequence, restore HostChunks, and hydrate GPU Sink [0..1] + Local Ring [loc_lo..n_full_blks)
        tiered_kv_.reset_sequence();
        if (n_full_blks > 0) {
            if (!tiered_kv_.import_blocks_host(n_full_blks, in.qsa_kv.data())) return false;
            if (!tiered_kv_.hydrate_hot_ring_h2d(n_full_blks, tail_toks, s_)) return false;
        }
        // 2. Restore GDN states, convs, PLE hist, K-envelopes, and partial tail block on s_
        for (int g = 0; g < N_GDN; ++g) {
            if (cudaMemcpyAsync(d_gdn_states_[g], in.gdn_states.data() + (size_t)g * gdn_st_each, gdn_st_each, cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
            if (cudaMemcpyAsync(d_gdn_convs_[g],  in.gdn_convs.data()  + (size_t)g * gdn_cv_each, gdn_cv_each, cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
        }
        if (ple_b > 0) {
            if (cudaMemcpyAsync(d_ple_hist_, in.ple_hist.data(), ple_b, cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
        }
        if (env_each > 0) {
            const uint8_t* esrc = in.qsa_env.data();
            for (int q = 0; q < N_QSA; ++q) {
                if (cudaMemcpyAsync(d_qsa_kmin_[q], esrc, env_each, cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
                esrc += env_each;
                if (cudaMemcpyAsync(d_qsa_kmax_[q], esrc, env_each, cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
                esrc += env_each;
            }
        }
        if (tail_toks > 0) {
            const int tslot = TieredKvManager::local_slot(n_full_blks);
            const size_t gpu_qs_off = (size_t)tslot * TieredKvManager::kQsBlkBytes;
            const size_t gpu_mt_off = tiered_kv_.gpu_meta_off() + (size_t)tslot * TieredKvManager::kMetaBlkBytes;
            const uint8_t* tsrc = in.qsa_tail.data();
            for (int q = 0; q < N_QSA; ++q) {
                uint8_t* kp = static_cast<uint8_t*>(d_qsa_k_[q]);
                uint8_t* vp = static_cast<uint8_t*>(d_qsa_v_[q]);
                if (cudaMemcpyAsync(kp + gpu_qs_off, tsrc, t_data_n, cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
                tsrc += t_data_n;
                if (cudaMemcpyAsync(kp + gpu_mt_off, tsrc, t_meta_n, cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
                tsrc += t_meta_n;
                if (cudaMemcpyAsync(vp + gpu_qs_off, tsrc, t_data_n, cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
                tsrc += t_data_n;
                if (cudaMemcpyAsync(vp + gpu_mt_off, tsrc, t_meta_n, cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
                tsrc += t_meta_n;
            }
        }
        if (d_qsa_sparse_page_) {
            cudaMemsetAsync(d_qsa_sparse_page_, 0xFF, (size_t)N_QSA * QSA_NKV * sizeof(int32_t), s_);
        }
        if (d_qsa_n_blks_) {
            cudaMemsetAsync(d_qsa_n_blks_, 0xFF, (size_t)N_QSA * QSA_NKV * sizeof(int32_t), s_);
        }
        if (d_qsa_slot_n_blks_) {
            cudaMemsetAsync(d_qsa_slot_n_blks_, 0xFF, (size_t)N_QSA * QSA_NKV * sizeof(int32_t), s_);
        }
        if (cudaStreamSynchronize(s_) != cudaSuccess) return false;
        pos_                = in.pos;
        ple_ctx_[0]         = in.ple_ctx[0];
        ple_ctx_[1]         = in.ple_ctx[1];
        tiered_flushed_blk_ = n_full_blks;
        tiered_last_page_   = -1;
        tiered_lru_warmed_  = false;
        tiered_kv_.prealloc_chunk_for_block(pos_ >> 6);
        tiered_kv_.prealloc_chunk_for_block((pos_ + 2048) >> 6);
        return true;
    }

    const size_t meta_off    = qsa_kv_meta_off(cfg_.max_ctx, QSA_NKV, QSA_HD, cfg_.kv_qmode);
    const size_t data_n      = (size_t)in.pos * row_data_b;
    const size_t meta_n      = (size_t)in.pos * row_meta_b;
    if (in.qsa_kv.size()     != (size_t)N_QSA * 2 * (data_n + meta_n)) return false;

    for (int g = 0; g < N_GDN; ++g) {
        if (cudaMemcpyAsync(d_gdn_states_[g], in.gdn_states.data() + (size_t)g * gdn_st_each, gdn_st_each, cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
        if (cudaMemcpyAsync(d_gdn_convs_[g],  in.gdn_convs.data()  + (size_t)g * gdn_cv_each, gdn_cv_each, cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
    }
    if (ple_b > 0) {
        if (cudaMemcpyAsync(d_ple_hist_, in.ple_hist.data(), ple_b, cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
    }
    const uint8_t* qsrc = in.qsa_kv.data();
    for (int q = 0; q < N_QSA; ++q) {
        uint8_t* kp = static_cast<uint8_t*>(d_qsa_k_[q]);
        uint8_t* vp = static_cast<uint8_t*>(d_qsa_v_[q]);
        if (cudaMemcpyAsync(kp, qsrc, data_n, cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
        qsrc += data_n;
        if (meta_n > 0) {
            if (cudaMemcpyAsync(kp + meta_off, qsrc, meta_n, cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
            qsrc += meta_n;
        }
        if (cudaMemcpyAsync(vp, qsrc, data_n, cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
        qsrc += data_n;
        if (meta_n > 0) {
            if (cudaMemcpyAsync(vp + meta_off, qsrc, meta_n, cudaMemcpyHostToDevice, s_) != cudaSuccess) return false;
            qsrc += meta_n;
        }
    }
    if (d_ptr_qsa_kmin_ != nullptr) {
        const int end_blk = in.pos >> 6;
        if (end_blk > 0) {
            op_qsa_update_k_envelope_range(d_ptr_qsa_k_, d_ptr_qsa_kmin_, d_ptr_qsa_kmax_,
                                           0, end_blk, N_QSA, cfg_.max_ctx, QSA_NKV, QSA_HD, cfg_.kv_qmode, s_);
        }
        cudaMemsetAsync(d_qsa_sparse_page_, 0xFF, (size_t)N_QSA * QSA_NKV * sizeof(int32_t), s_);
    }
    if (cudaStreamSynchronize(s_) != cudaSuccess) return false;
    pos_        = in.pos;
    ple_ctx_[0] = in.ple_ctx[0];
    ple_ctx_[1] = in.ple_ctx[1];
    return true;
}

// ============================================================================
// v8 Pillar 5: Lazy Stochastic Sampling Buffers, Graphs, & Rejection Verify
// ============================================================================
bool Qwen4Sm75Engine::ensure_samp_bufs() {
    if (d_samp_slab_) return true;
    auto layout = [&](AllocCursor& c) {
        d_samp_logits_    = c.take<float>((size_t)MAX_T * V);
        d_samp_rep_ids_   = c.take<int32_t>(MAX_REP_IDS);
        d_samp_query_ids_ = c.take<int32_t>(MAX_T);
        d_samp_top_ids_   = c.take<int32_t>((size_t)MAX_T * 128);
        d_samp_top_vals_  = c.take<float>((size_t)MAX_T * 128);
        d_samp_stats_     = c.take<float>((size_t)MAX_T * 3);
    };
    AllocCursor c1;
    layout(c1);
    if (cudaMalloc(&d_samp_slab_, c1.pos) != cudaSuccess) {
        d_samp_slab_ = nullptr;
        return false;
    }
    AllocCursor c2{0, d_samp_slab_};
    layout(c2);
    if (cudaHostAlloc(&h_samp_rep_pin_,   (size_t)MAX_REP_IDS * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_samp_q_pin_,     (size_t)MAX_T * sizeof(int32_t),       cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_samp_tids_pin_,  (size_t)MAX_T * 128 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_samp_tvals_pin_, (size_t)MAX_T * 128 * sizeof(float),   cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_samp_stats_pin_, (size_t)MAX_T * 3 * sizeof(float),     cudaHostAllocDefault) != cudaSuccess) {
        return false;
    }
    std::fprintf(stderr, "[qwen4-sm75] Lazily allocated v8 Stochastic Sampling slab: %.2f MiB VRAM\n", c1.pos / 1048576.0);
    return true;
}

bool Qwen4Sm75Engine::ensure_graph_t1_samp(std::string& err) {
    if (graph_t1_samp_) return true;
    CK_RET(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal), "begin capture T=1 samp");
    record_forward(1, true, true, false, s_, 256u);
    if (!sm75_matmul_top128(lm_head_, act_d_, d_samp_logits_,
                            d_samp_top_ids_, d_samp_top_vals_, d_samp_stats_,
                            1, s_, cfg_.core_lm_head)) {
        sm75_matmul(lm_head_, act_d_, nullptr, d_samp_logits_, 1, d_split_, s_);
        op_logits_top128_stats(d_samp_logits_, nullptr, 0, nullptr, nullptr,
                               1, V, 0.0f, 1.0f,
                               d_samp_top_ids_, d_samp_top_vals_, d_samp_stats_, s_);
    }
    cudaMemcpyAsync(h_samp_tids_pin_,  d_samp_top_ids_,  128 * sizeof(int32_t), cudaMemcpyDeviceToHost, s_);
    cudaMemcpyAsync(h_samp_tvals_pin_, d_samp_top_vals_, 128 * sizeof(float),   cudaMemcpyDeviceToHost, s_);
    cudaMemcpyAsync(h_samp_stats_pin_, d_samp_stats_,    3 * sizeof(float),     cudaMemcpyDeviceToHost, s_);
    cudaGraph_t g = nullptr;
    CK_RET(cudaStreamEndCapture(s_, &g), "end capture T=1 samp");
    CK_RET(cudaGraphInstantiate(&graph_t1_samp_, g, 0), "instantiate T=1 samp");
    cudaGraphDestroy(g);
    CK_RET(cudaGraphUpload(graph_t1_samp_, s_), "upload T=1 samp");
    CK_RET(cudaStreamSynchronize(s_), "sync T=1 samp");
    return true;
}

bool Qwen4Sm75Engine::ensure_graph_t1_samp_seg_last(std::string& err) {
    if (graph_t1_samp_seg_last_) return true;
    CK_RET(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal), "begin capture T=1 samp seg_last");
    record_forward(1, true, true, false, s_, 256u, true, true, false, N_QSA);
    if (!sm75_matmul_top128(lm_head_, act_d_, d_samp_logits_,
                            d_samp_top_ids_, d_samp_top_vals_, d_samp_stats_,
                            1, s_, cfg_.core_lm_head)) {
        sm75_matmul(lm_head_, act_d_, nullptr, d_samp_logits_, 1, d_split_, s_);
        op_logits_top128_stats(d_samp_logits_, nullptr, 0, nullptr, nullptr,
                               1, V, 0.0f, 1.0f,
                               d_samp_top_ids_, d_samp_top_vals_, d_samp_stats_, s_);
    }
    cudaMemcpyAsync(h_samp_tids_pin_,  d_samp_top_ids_,  128 * sizeof(int32_t), cudaMemcpyDeviceToHost, s_);
    cudaMemcpyAsync(h_samp_tvals_pin_, d_samp_top_vals_, 128 * sizeof(float),   cudaMemcpyDeviceToHost, s_);
    cudaMemcpyAsync(h_samp_stats_pin_, d_samp_stats_,    3 * sizeof(float),     cudaMemcpyDeviceToHost, s_);
    cudaGraph_t g = nullptr;
    CK_RET(cudaStreamEndCapture(s_, &g), "end capture T=1 samp seg_last");
    CK_RET(cudaGraphInstantiate(&graph_t1_samp_seg_last_, g, 0), "instantiate T=1 samp seg_last");
    cudaGraphDestroy(g);
    CK_RET(cudaGraphUpload(graph_t1_samp_seg_last_, s_), "upload T=1 samp seg_last");
    CK_RET(cudaStreamSynchronize(s_), "sync T=1 samp seg_last");
    return true;
}

bool Qwen4Sm75Engine::ensure_graph_ver_samp(int T, std::string& err) {
    if (graph_ver_samp_[T]) return true;
    CK_RET(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal), "begin capture ver samp");
    record_forward(T, false, true, true, s_, 256u);
    if (!sm75_matmul_top128(lm_head_, act_d_, d_samp_logits_,
                            d_samp_top_ids_, d_samp_top_vals_, d_samp_stats_,
                            T, s_, cfg_.core_lm_head)) {
        sm75_matmul(lm_head_, act_d_, nullptr, d_samp_logits_, T, d_split_, s_);
        op_logits_top128_stats(d_samp_logits_, nullptr, 0, nullptr, nullptr,
                               T, V, 0.0f, 1.0f,
                               d_samp_top_ids_, d_samp_top_vals_, d_samp_stats_, s_);
    }
    cudaMemcpyAsync(h_samp_tids_pin_,  d_samp_top_ids_,  (size_t)T * 128 * sizeof(int32_t), cudaMemcpyDeviceToHost, s_);
    cudaMemcpyAsync(h_samp_tvals_pin_, d_samp_top_vals_, (size_t)T * 128 * sizeof(float),   cudaMemcpyDeviceToHost, s_);
    cudaMemcpyAsync(h_samp_stats_pin_, d_samp_stats_,    (size_t)T * 3 * sizeof(float),     cudaMemcpyDeviceToHost, s_);
    cudaGraph_t g = nullptr;
    CK_RET(cudaStreamEndCapture(s_, &g), "end capture ver samp");
    CK_RET(cudaGraphInstantiate(&graph_ver_samp_[T], g, 0), "instantiate ver samp");
    cudaGraphDestroy(g);
    CK_RET(cudaGraphUpload(graph_ver_samp_[T], s_), "upload ver samp");
    CK_RET(cudaStreamSynchronize(s_), "sync ver samp");
    return true;
}

bool Qwen4Sm75Engine::ensure_graph_ver_samp_seg_last(int T, std::string& err) {
    if (T < 2 || T > MAX_T) return false;
    if (graph_ver_samp_seg_last_[T]) return true;
    CK_RET(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal), "begin capture ver samp seg_last");
    record_forward(T, false, true, true, s_, 256u, true, true, false, N_QSA);
    if (!sm75_matmul_top128(lm_head_, act_d_, d_samp_logits_,
                            d_samp_top_ids_, d_samp_top_vals_, d_samp_stats_,
                            T, s_, cfg_.core_lm_head)) {
        sm75_matmul(lm_head_, act_d_, nullptr, d_samp_logits_, T, d_split_, s_);
        op_logits_top128_stats(d_samp_logits_, nullptr, 0, nullptr, nullptr,
                               T, V, 0.0f, 1.0f,
                               d_samp_top_ids_, d_samp_top_vals_, d_samp_stats_, s_);
    }
    cudaMemcpyAsync(h_samp_tids_pin_,  d_samp_top_ids_,  (size_t)T * 128 * sizeof(int32_t), cudaMemcpyDeviceToHost, s_);
    cudaMemcpyAsync(h_samp_tvals_pin_, d_samp_top_vals_, (size_t)T * 128 * sizeof(float),   cudaMemcpyDeviceToHost, s_);
    cudaMemcpyAsync(h_samp_stats_pin_, d_samp_stats_,    (size_t)T * 3 * sizeof(float),     cudaMemcpyDeviceToHost, s_);
    cudaGraph_t g = nullptr;
    CK_RET(cudaStreamEndCapture(s_, &g), "end capture ver samp seg_last");
    CK_RET(cudaGraphInstantiate(&graph_ver_samp_seg_last_[T], g, 0), "instantiate ver samp seg_last");
    cudaGraphDestroy(g);
    CK_RET(cudaGraphUpload(graph_ver_samp_seg_last_[T], s_), "upload ver samp seg_last");
    CK_RET(cudaStreamSynchronize(s_), "sync ver samp seg_last");
    return true;
}

bool Qwen4Sm75Engine::step_t1_stochastic(int32_t tok, float temp, float rep_penalty,
                                         const int32_t* rep_ids, int n_rep, Top128Row& out_row, StepTiming* tm) {
    (void)temp;
    if (!ensure_samp_bufs()) return false;
    CpuColdMoeEngine::StepGuard cpu_guard(cpu_moe_);
    auto t0 = std::chrono::steady_clock::now();
    std::string err;
    if (cfg_.use_graphs && !graph_t1_samp_) {
        if (!ensure_graph_t1_samp(err)) { std::fprintf(stderr, "Graph err: %s\n", err.c_str()); return false; }
    }
    embed_ram_.gather(&tok, 1, h_x0_pin_);
    if (!cfg_.ple_gguf.empty()) ple_ram_.gather(&tok, 1, ple_ctx_, h_ple_pin_);
    auto t1 = std::chrono::steady_clock::now();

    if (commit_pending_) {
        cudaStreamWaitEvent(s_, ev_join_, 0);
        commit_pending_ = false;
    }
    h_meta_pin_[0] = pos_;
    cudaMemcpyAsync(d_pos0_, h_meta_pin_, 4, cudaMemcpyHostToDevice, s_);
    cudaMemcpyAsync(d_x0_, h_x0_pin_, D * 4, cudaMemcpyHostToDevice, s_);
    if (!cfg_.ple_gguf.empty()) cudaMemcpyAsync(d_ple_emb_, h_ple_pin_, D * 4, cudaMemcpyHostToDevice, s_);

    const bool need_rep = (rep_penalty > 1.0f + 1e-6f);
    int n_rep_eff = 0;
    if (need_rep && rep_ids && n_rep > 0) {
        n_rep_eff = std::min(n_rep, MAX_REP_IDS);
        std::memcpy(h_samp_rep_pin_, rep_ids, (size_t)n_rep_eff * sizeof(int32_t));
        cudaMemcpyAsync(d_samp_rep_ids_, h_samp_rep_pin_, (size_t)n_rep_eff * sizeof(int32_t), cudaMemcpyHostToDevice, s_);
    }

    static constexpr int kTieredSyncPos = (TieredKvManager::kSinkBlks + TieredKvManager::kLocalRing) * 64 - 32;
    const bool need_tiered_res = tiered_kv_.is_ready() && (pos_ >= kTieredSyncPos) && ((pos_ >> 4) != tiered_last_page_);
    bool fused_top128 = false;
    if (cfg_.use_graphs && !need_tiered_res) {
        cudaGraphLaunch(graph_t1_samp_, s_);
        fused_top128 = true;
    } else if (cfg_.use_graphs && need_tiered_res && ensure_graph_t1_seg(err) && ensure_graph_t1_samp_seg_last(err)) {
        // V20.2.2/V20.3: Zero-VRAM reuse of Greedy 11-seg T=1 Segments 0..9 + fused Top-128 seg_last!
        for (int seg = 0; seg < N_QSA; ++seg) {
            cudaGraphLaunch(graph_t1_seg_[seg], s_);
            tiered_kv_.finish_gpu_try_resolve(
                seg, pos_,
                d_qsa_blk_list_    + (size_t)seg * QSA_NKV * 512,
                d_qsa_n_blks_      + (size_t)seg * QSA_NKV,
                d_qsa_slot_list_   + (size_t)seg * QSA_NKV * 512,
                d_qsa_slot_n_blks_ + (size_t)seg * QSA_NKV, s_);
        }
        cudaGraphLaunch(graph_t1_samp_seg_last_, s_);
        tiered_last_page_ = pos_ >> 4;
        fused_top128 = true;
    } else {
        record_forward(1, true, true, false, s_, 256u, true, need_tiered_res);
        if (need_tiered_res) tiered_last_page_ = pos_ >> 4;
        if (!need_rep && sm75_matmul_top128(lm_head_, act_d_, d_samp_logits_,
                                            d_samp_top_ids_, d_samp_top_vals_, d_samp_stats_,
                                            1, s_, cfg_.core_lm_head)) {
            cudaMemcpyAsync(h_samp_tids_pin_,  d_samp_top_ids_,  128 * sizeof(int32_t), cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(h_samp_tvals_pin_, d_samp_top_vals_, 128 * sizeof(float),   cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(h_samp_stats_pin_, d_samp_stats_,    3 * sizeof(float),     cudaMemcpyDeviceToHost, s_);
            fused_top128 = true;
        }
    }
    auto run_full_logits_t1 = [&]() {
        // act_d_ still holds the exact final hidden state after graph or eager forward!
        sm75_matmul(lm_head_, act_d_, nullptr, d_samp_logits_, 1, d_split_, s_);
        op_logits_top128_stats(d_samp_logits_, d_samp_rep_ids_, n_rep_eff, nullptr, nullptr,
                               1, V, 0.0f, rep_penalty,
                               d_samp_top_ids_, d_samp_top_vals_, d_samp_stats_, s_);
        cudaMemcpyAsync(h_samp_tids_pin_,  d_samp_top_ids_,  128 * sizeof(int32_t), cudaMemcpyDeviceToHost, s_);
        cudaMemcpyAsync(h_samp_tvals_pin_, d_samp_top_vals_, 128 * sizeof(float),   cudaMemcpyDeviceToHost, s_);
        cudaMemcpyAsync(h_samp_stats_pin_, d_samp_stats_,    3 * sizeof(float),     cudaMemcpyDeviceToHost, s_);
    };
    if (!fused_top128 || need_rep) {
        run_full_logits_t1();
    }
    if (cudaStreamSynchronize(s_) != cudaSuccess) return false;
    if (fused_top128 && !need_rep && h_samp_stats_pin_[2] > 16384.0f) {
        // Rare candidate-buffer overflow safety guard -> exact full-logits fallback (0% approximation!)
        run_full_logits_t1();
        if (cudaStreamSynchronize(s_) != cudaSuccess) return false;
    }
    auto t2 = std::chrono::steady_clock::now();

    std::memcpy(out_row.ids,  h_samp_tids_pin_,  128 * sizeof(int32_t));
    std::memcpy(out_row.vals, h_samp_tvals_pin_, 128 * sizeof(float));
    out_row.row_max     = h_samp_stats_pin_[0];
    out_row.Z_full      = h_samp_stats_pin_[1];
    out_row.query_logit = h_samp_stats_pin_[2];

    ple_ctx_[0] = ple_ctx_[1];
    ple_ctx_[1] = tok;
    pos_ += 1;
    if (tiered_kv_.is_ready() && (pos_ >> 6) > tiered_flushed_blk_) {
        tiered_kv_.flush_blocks_d2h(tiered_flushed_blk_, pos_ >> 6, s_);
        tiered_flushed_blk_ = pos_ >> 6;
    }

    if (tm) {
        tm->ple_cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        tm->gpu_ms     = std::chrono::duration<double, std::milli>(t2 - t1).count();
        tm->total_ms   = std::chrono::duration<double, std::milli>(t2 - t0).count();
    }
    return true;
}

bool Qwen4Sm75Engine::verify_window_stochastic(const int32_t* draft_ids, int T, float temp, float rep_penalty,
                                               const int32_t* rep_ids, int n_rep, Top128Row* out_rows, StepTiming* tm) {
    if (T < 2 || T > MAX_T) return false;
    int32_t  parent[MAX_T];
    int32_t  depth[MAX_T];
    uint32_t mask[MAX_T];
    for (int i = 0; i < T; ++i) {
        parent[i] = i - 1;
        depth[i]  = i;
        mask[i]   = (1u << (i + 1)) - 1u;
    }
    return verify_tree_stochastic(draft_ids, parent, depth, mask, T, temp, rep_penalty, rep_ids, n_rep, out_rows, tm);
}

bool Qwen4Sm75Engine::verify_tree_stochastic(const int32_t* draft_ids, const int32_t* parent, const int32_t* depth,
                                             const uint32_t* mask, int T, float temp, float rep_penalty,
                                             const int32_t* rep_ids, int n_rep, Top128Row* out_rows, StepTiming* tm) {
    (void)temp;
    if (T < 2 || T > MAX_T || !ensure_samp_bufs()) return false;
    CpuColdMoeEngine::StepGuard cpu_guard(cpu_moe_);
    auto t0 = std::chrono::steady_clock::now();
    std::string err;
    if (cfg_.use_graphs && !graph_ver_samp_[T]) {
        if (!ensure_graph_ver_samp(T, err)) { std::fprintf(stderr, "Graph err: %s\n", err.c_str()); return false; }
    }
    embed_ram_.gather(draft_ids, T, h_x0_pin_);
    if (!cfg_.ple_gguf.empty()) ple_ram_.gather_tree(draft_ids, parent, T, ple_ctx_, h_ple_pin_);
    auto t1 = std::chrono::steady_clock::now();

    if (commit_pending_) {
        cudaStreamWaitEvent(s_, ev_join_, 0);
        commit_pending_ = false;
    }
    h_meta_pin_[0] = pos_;
    for (int i = 0; i < T; ++i) {
        h_meta_pin_[1 + i]  = draft_ids[i];
        h_meta_pin_[64 + i] = parent[i];
        h_meta_pin_[80 + i] = depth[i];
        reinterpret_cast<uint32_t*>(h_meta_pin_)[96 + i] = mask[i];
    }
    cudaMemcpyAsync(d_pos0_,          h_meta_pin_,      4,     cudaMemcpyHostToDevice, s_);
    cudaMemcpyAsync(d_draft_ids_,     h_meta_pin_ + 1,  T * 4, cudaMemcpyHostToDevice, s_);
    cudaMemcpyAsync(d_tree_parent_,   h_meta_pin_ + 64, T * 4, cudaMemcpyHostToDevice, s_);
    cudaMemcpyAsync(d_tree_depth_,    h_meta_pin_ + 80, T * 4, cudaMemcpyHostToDevice, s_);
    cudaMemcpyAsync(d_tree_mask_,     h_meta_pin_ + 96, T * 4, cudaMemcpyHostToDevice, s_);
    cudaMemcpyAsync(d_x0_,            h_x0_pin_, (size_t)T * D * 4, cudaMemcpyHostToDevice, s_);
    if (!cfg_.ple_gguf.empty()) cudaMemcpyAsync(d_ple_emb_, h_ple_pin_, (size_t)T * D * 4, cudaMemcpyHostToDevice, s_);

    const bool need_rep = (rep_penalty > 1.0f + 1e-6f);
    int n_rep_eff = 0;
    if (need_rep && rep_ids && n_rep > 0) {
        n_rep_eff = std::min(n_rep, MAX_REP_IDS);
        std::memcpy(h_samp_rep_pin_, rep_ids, (size_t)n_rep_eff * sizeof(int32_t));
        cudaMemcpyAsync(d_samp_rep_ids_, h_samp_rep_pin_, (size_t)n_rep_eff * sizeof(int32_t), cudaMemcpyHostToDevice, s_);
    }

    static constexpr int kTieredSyncPos = (TieredKvManager::kSinkBlks + TieredKvManager::kLocalRing) * 64 - 32;
    const bool need_tiered_res = tiered_kv_.is_ready() && (pos_ >= kTieredSyncPos) && ((pos_ >> 4) != tiered_last_page_);
    bool fused_top128 = false;
    if (cfg_.use_graphs && !need_tiered_res) {
        cudaGraphLaunch(graph_ver_samp_[T], s_);
        fused_top128 = true;
    } else if (cfg_.use_graphs && need_tiered_res && ensure_graph_ver_seg(T, err) && ensure_graph_ver_samp_seg_last(T, err)) {
        // V20.2.2/V20.3: Zero-VRAM reuse of Greedy 11-seg Verify Segments 0..9 + fused Top-128 seg_last!
        for (int seg = 0; seg < N_QSA; ++seg) {
            cudaGraphLaunch(graph_ver_seg_[T][seg], s_);
            tiered_kv_.finish_gpu_try_resolve(
                seg, pos_,
                d_qsa_blk_list_    + (size_t)seg * QSA_NKV * 512,
                d_qsa_n_blks_      + (size_t)seg * QSA_NKV,
                d_qsa_slot_list_   + (size_t)seg * QSA_NKV * 512,
                d_qsa_slot_n_blks_ + (size_t)seg * QSA_NKV, s_);
        }
        cudaGraphLaunch(graph_ver_samp_seg_last_[T], s_);
        tiered_last_page_ = pos_ >> 4;
        fused_top128 = true;
    } else {
        record_forward(T, false, true, true, s_, 256u, true, need_tiered_res);
        if (need_tiered_res) tiered_last_page_ = pos_ >> 4;
        if (!need_rep && sm75_matmul_top128(lm_head_, act_d_, d_samp_logits_,
                                            d_samp_top_ids_, d_samp_top_vals_, d_samp_stats_,
                                            T, s_, cfg_.core_lm_head)) {
            cudaMemcpyAsync(h_samp_tids_pin_,  d_samp_top_ids_,  (size_t)T * 128 * sizeof(int32_t), cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(h_samp_tvals_pin_, d_samp_top_vals_, (size_t)T * 128 * sizeof(float),   cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(h_samp_stats_pin_, d_samp_stats_,    (size_t)T * 3 * sizeof(float),     cudaMemcpyDeviceToHost, s_);
            fused_top128 = true;
        }
    }
    auto run_full_logits_ver = [&]() {
        // act_d_ still holds the exact final hidden states for all T tree nodes!
        sm75_matmul(lm_head_, act_d_, nullptr, d_samp_logits_, T, d_split_, s_);
        op_logits_top128_stats(d_samp_logits_, d_samp_rep_ids_, n_rep_eff, d_draft_ids_, nullptr,
                               T, V, 0.0f, rep_penalty,
                               d_samp_top_ids_, d_samp_top_vals_, d_samp_stats_, s_, d_tree_mask_);
        cudaMemcpyAsync(h_samp_tids_pin_,  d_samp_top_ids_,  (size_t)T * 128 * sizeof(int32_t), cudaMemcpyDeviceToHost, s_);
        cudaMemcpyAsync(h_samp_tvals_pin_, d_samp_top_vals_, (size_t)T * 128 * sizeof(float),   cudaMemcpyDeviceToHost, s_);
        cudaMemcpyAsync(h_samp_stats_pin_, d_samp_stats_,    (size_t)T * 3 * sizeof(float),     cudaMemcpyDeviceToHost, s_);
    };
    if (!fused_top128 || need_rep) {
        run_full_logits_ver();
    }
    if (cudaStreamSynchronize(s_) != cudaSuccess) return false;
    if (fused_top128 && !need_rep) {
        bool overflow = false;
        for (int i = 0; i < T; ++i) {
            if (h_samp_stats_pin_[i * 3 + 2] > 16384.0f) { overflow = true; break; }
        }
        if (overflow) {
            run_full_logits_ver();
            if (cudaStreamSynchronize(s_) != cudaSuccess) return false;
        }
    }
    auto t2 = std::chrono::steady_clock::now();

    for (int i = 0; i < T; ++i) {
        std::memcpy(out_rows[i].ids,  h_samp_tids_pin_  + (size_t)i * 128, 128 * sizeof(int32_t));
        std::memcpy(out_rows[i].vals, h_samp_tvals_pin_ + (size_t)i * 128, 128 * sizeof(float));
        out_rows[i].row_max     = h_samp_stats_pin_[i * 3 + 0];
        out_rows[i].Z_full      = h_samp_stats_pin_[i * 3 + 1];
        out_rows[i].query_logit = h_samp_stats_pin_[i * 3 + 2];
    }

    if (tm) {
        tm->ple_cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        tm->gpu_ms     = std::chrono::duration<double, std::milli>(t2 - t1).count();
        tm->total_ms   = std::chrono::duration<double, std::milli>(t2 - t0).count();
    }
    return true;
}

bool Qwen4Sm75Engine::commit_stochastic(const int32_t* draft_ids, int T, int keep, const int32_t* win_path) {
    if (keep < 1 || keep > T || T > MAX_T) return false;
    h_meta_pin_[32] = keep;
    bool non_linear = false;
    for (int i = 0; i < keep; ++i) {
        const int32_t idx = win_path ? win_path[i] : i;
        h_meta_pin_[34 + i] = idx;
        if (idx != i) non_linear = true;
    }
    // V20.3: Copy d_keep_/d_win_path_ on s_, compact winning-branch taps on s_ BEFORE DFlash2 reads them,
    // then fork Commit Graph onto secondary stream s_sh_ (100% overlap with next round's DFlash2!).
    cudaMemcpyAsync(d_keep_,     h_meta_pin_ + 32, 4,        cudaMemcpyHostToDevice, s_);
    cudaMemcpyAsync(d_win_path_, h_meta_pin_ + 34, keep * 4, cudaMemcpyHostToDevice, s_);
    if (non_linear) {
        op_taps_compact(d_taps_packed_, d_keep_, d_win_path_, 5 * D, s_);
    }
    if (cfg_.commit_mode == 2 || !s_sh_) {
        if (cfg_.use_graphs && graph_com_) {
            cudaGraphLaunch(graph_com_, s_);
        } else {
            record_commit(s_);
        }
        commit_pending_ = false;
    } else {
        cudaEventRecord(ev_fork_, s_);
        cudaStreamWaitEvent(s_sh_, ev_fork_, 0);
        if (cfg_.use_graphs && graph_com_) {
            cudaGraphLaunch(graph_com_, s_sh_);
        } else {
            record_commit(s_sh_);
        }
        cudaEventRecord(ev_join_, s_sh_);
        commit_pending_ = true;
    }
    for (int i = 0; i < keep; ++i) {
        const int32_t idx = win_path ? win_path[i] : i;
        ple_ctx_[0] = ple_ctx_[1];
        ple_ctx_[1] = draft_ids[idx];
    }
    pos_ += keep;
    if (tiered_kv_.is_ready() && (pos_ >> 6) > tiered_flushed_blk_) {
        if (commit_pending_) {
            cudaStreamWaitEvent(s_, ev_join_, 0);
            commit_pending_ = false;
        }
        tiered_kv_.flush_blocks_d2h(tiered_flushed_blk_, pos_ >> 6, s_);
        tiered_flushed_blk_ = pos_ >> 6;
    }
    return true;
}

} // namespace q4sm75
