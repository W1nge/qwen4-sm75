#pragma once

#include "sm75_types.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace q4sm75 {

// ============================================================================
// v9.5 v4 CPU+GPU Heterogeneous Cold-Expert Co-Execution (Pinned Spin-Mailbox)
// Keeps 100% bit-exact UD-IQ4_XS Lossless weights:
//   - Decode (T=1..8): 8 pinned P-cores @ max turbo (E-cores asleep = 0W!),
//     256-bit hsum4 VEX AVX-VNNI + zero-false-sharing 64B CpuDnBlk.
//   - Prefill (T=256): 8P + 8E = 16 physical cores with fine-grained m<=6
//     task splitting, 1x weight unpack across m tokens, and P-core tail guard!
// ============================================================================

struct alignas(64) CpuMoeMailbox {
    static constexpr int kMaxT     = 512;
    static constexpr int kMaxPairs = 512 * 8;
    static constexpr int kD        = 2048;
    static constexpr int kI        = 512;
    static constexpr int kNBlk     = kD / 32; // 64

    // GPU -> CPU control header (isolated cache line)
    alignas(64) volatile uint32_t req_seq;
    int32_t layer;
    int32_t mode;      // 0 = T=1 direct, 1 = grouped T>=2
    int32_t n_pairs;
    int32_t n_toks;

    // CPU -> GPU completion ack (separate cache line -> zero false sharing!)
    alignas(64) volatile uint32_t ack_seq;

    // Active cold pair descriptors (only populated for cold hits!)
    alignas(64) int32_t pair_ltok[kMaxPairs]; // compact token idx 0..n_toks-1
    alignas(64) int32_t pair_gtok[kMaxPairs]; // original token idx 0..T-1
    alignas(64) int32_t pair_slot[kMaxPairs]; // top_k slot idx 0..7
    alignas(64) int32_t pair_exp[kMaxPairs];  // expert id 0..255

    // Compact Q8_1 input activations ONLY for tokens hitting a cold expert
    alignas(64) int8_t  x_dp[kMaxT * kD];
    alignas(64) float   x_d[kMaxT * kNBlk];

    // Cold expert DN outputs indexed by pair p = 0..n_pairs-1
    alignas(64) float   y_out[kMaxPairs * kD];
};

// GPU-local VRAM sync/scratch struct (zero PCIe readback & single-poller broadcast in GPU L2!)
struct alignas(64) GpuCpuSync {
    uint32_t mb_seq;
    uint32_t wait_seq;
    uint32_t poller_seq;
    uint32_t done_seq;
    int32_t  n_toks;
    int32_t  n_pairs;
    int32_t  pad[10];
    int32_t  tok_list[512];
};

// Zero-padding 4-row x 2048-dim IQ4_XS Gate or Up tile: EXACTLY 4,416 B = 69 x 64B cache lines!
struct alignas(64) CpuGuTile4 {
    uint16_t d[8][4];    // [sb=0..7][row0..3] fp16 superblock scale (64 B)
    int8_t   ls[64][4];  // [blk=0..63][row0..3] signed (ls - 32)   (256 B)
    uint8_t  qs[64][64]; // [blk=0..63][row0..3 * 16B] lo4=0..15, hi4=16..31 (4,096 B)
};
static_assert(sizeof(CpuGuTile4) == 4416, "CpuGuTile4 must be 4416 bytes (69 cache lines)");

// Compact 4-row x 512-dim Q4_K Down tile: 1,216 B = 19 x 64B cache lines!
struct alignas(64) CpuDnTile4 {
    uint16_t d[2][4];    // 16 B
    uint16_t dm[2][4];   // 16 B
    uint8_t  sc[16][4];  // 64 B
    uint8_t  mn[16][4];  // 64 B
    uint8_t  qs[16][64]; // 1,024 B
    uint8_t  pad[32];    // pad to 1,216 B (19 x 64B cache lines)
};
static_assert(sizeof(CpuDnTile4) == 1216, "CpuDnTile4 must be 1216 bytes (19 cache lines)");

// 64-byte cache-line-isolated intermediate Q8_1 block -> ZERO false sharing across 8 P-cores!
struct alignas(64) CpuDnBlk {
    int8_t  q[32];
    float   d;
    float   s;
    uint8_t pad[24];
};
static_assert(sizeof(CpuDnBlk) == 64, "CpuDnBlk must be 64 bytes");

class CpuColdMoeEngine {
public:
    static constexpr int kL    = 40;
    static constexpr int kNExp = 256;
    static constexpr int kD    = 2048;
    static constexpr int kI    = 512;
    static constexpr int kGuTilesPerExp = (2 * kI) / 4; // 256 tiles (128 Gate + 128 Up) = 1.078 MiB
    static constexpr int kDnTilesPerExp = kD / 4;       // 512 tiles = 0.594 MiB -> 1.672 MiB total!
    static constexpr int kMaxGangM      = 16;

    CpuColdMoeEngine() = default;
    ~CpuColdMoeEngine();
    CpuColdMoeEngine(const CpuColdMoeEngine&) = delete;
    CpuColdMoeEngine& operator=(const CpuColdMoeEngine&) = delete;

    bool init(CpuMoeMailbox* h_mailbox, const std::vector<uint8_t>& is_ram_cold, std::string& err);

    void ingest_cold_expert(int l, int e, const uint8_t* sm75_gu_blob, size_t gu_meta_off,
                            const uint8_t* sm75_dn_blob, size_t dn_meta_off);

    void start_workers();

    // Decode step guard: wakes strictly 8 P-cores (E-cores stay asleep @ 0W for max P-core turbo!)
    void begin_step();
    void end_step();

    // Prefill step guard: wakes 8 P-cores + up to 8 E-cores (16 physical cores!) ONLY during prefill chunks!
    void begin_prefill();
    void end_prefill();

    struct StepGuard {
        CpuColdMoeEngine* e;
        explicit StepGuard(CpuColdMoeEngine& eng) : e(&eng) { e->begin_step(); }
        ~StepGuard() { if (e) e->end_step(); }
        StepGuard(const StepGuard&) = delete;
        StepGuard& operator=(const StepGuard&) = delete;
    };

    struct PrefillGuard {
        CpuColdMoeEngine* e;
        explicit PrefillGuard(CpuColdMoeEngine& eng) : e(&eng) { e->begin_prefill(); }
        ~PrefillGuard() { if (e) e->end_prefill(); }
        PrefillGuard(const PrefillGuard&) = delete;
        PrefillGuard& operator=(const PrefillGuard&) = delete;
    };

    void destroy();

    bool ready() const { return started_; }
    size_t ram_bytes() const { return ram_bytes_; }
    int num_cold_experts() const { return n_cold_tot_; }
    int num_threads() const { return n_threads_; }
    bool has_vnni() const { return has_vnni_; }
    static bool host_has_avx_vnni();

private:
    void coordinator_loop();
    void pcore_worker_loop(int ti);
    void ecore_worker_loop(int ei);
    void process_mailbox_request();
    void run_single_expert_gang(int slot, const int* p_idx, int m);
    void run_expert_on_thread(int slot, const int* p_idx, int m);

    CpuMoeMailbox* mb_ = nullptr;
    int32_t slot_of_[kL][kNExp] = {};
    int n_cold_tot_ = 0;
    size_t ram_bytes_ = 0;
    CpuGuTile4* gu_tiles_ = nullptr;
    CpuDnTile4* dn_tiles_ = nullptr;

    int n_threads_ = 0;   // Physical P-cores (8)
    int n_ecores_  = 0;   // Physical E-core prefill helpers (up to 8, leaving 4 E-cores free for Windows/CUDA!)
    bool has_vnni_ = false;
    bool started_  = false;
    std::vector<uint64_t> pcore_masks_;
    std::vector<uint64_t> ecore_masks_;
    std::thread coord_thread_;
    std::vector<std::thread> pcore_threads_;
    std::vector<std::thread> ecore_threads_;

    // P-core wake/sleep state (auto-sleeps after 50ms idle)
    std::mutex wake_mu_;
    std::condition_variable wake_cv_;
    std::atomic<bool> hot_{false};
    std::atomic<int>  in_flight_{0};

    // Separate E-core wake/sleep state (ONLY hot inside PrefillGuard!)
    std::mutex pf_mu_;
    std::condition_variable pf_cv_;
    std::atomic<bool> pf_hot_{false};
    std::atomic<int>  pf_in_flight_{0};

    std::atomic<bool> stop_{false};
    std::atomic<int>  threads_ready_{0};
    uint32_t last_seq_ = 0;

    // Fine-grained balanced prefill task (m <= 6 tokens per task!)
    struct PfTask {
        int slot;
        int off;
        int m;
    };

    struct GangJob {
        int mode = 0;       // 1 = GU+SwiGLU gang, 2 = DN gang, 3 = Prefill parallel s127 + fine-grained LPT work-stealing
        int slot = 0;
        const int* p_idx = nullptr;
        int m = 0;
        // For mode == 3
        int n_toks = 0;
        int n_tasks = 0;
        int e_limit = 0;    // E-cores only steal tasks < e_limit (final tasks reserved for fast P-cores!)
        const PfTask* tasks = nullptr;
        const int* grp_pairs = nullptr;
    };
    GangJob cur_job_{};
    alignas(64) std::atomic<uint32_t> job_gen_{0};
    // Lock-free opt-in E-core gate: bits[63:16]=gen, bit[15]=open, bits[14:0]=active_ecores.
    // Sleeping/OS-starved E-cores that miss the open window NEVER block the coordinator!
    alignas(64) std::atomic<uint64_t> pf_e_gate_{0};
    uint64_t pf_e_seq_ = 0;
    alignas(64) std::atomic<int>      job_done_{0};
    alignas(64) std::atomic<int>      s127_done_{0};
    alignas(64) std::atomic<int>      pf_next_t_{0};

    alignas(64) int32_t tok_s127_[CpuMoeMailbox::kMaxT][kD / 32] = {};
    alignas(64) CpuDnBlk gang_dn_blk_[kMaxGangM][kI / 32] = {};

    uint64_t stat_reqs_ = 0;
    uint64_t stat_pairs_ = 0;
    uint64_t stat_groups_ = 0;
    uint64_t stat_cpu_ns_ = 0;
    uint64_t stat_pf_reqs_ = 0;
    uint64_t stat_pf_ns_ = 0;
};

} // namespace q4sm75
